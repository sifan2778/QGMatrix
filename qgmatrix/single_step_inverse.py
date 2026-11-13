"""Direct canonical inverses for additive and dominance single-step matrices.

The canonical Martini construction replaces the genotyped block of a
pedigree relationship matrix while retaining its conditional pedigree
structure.  If ``K_A`` is the full pedigree relationship matrix, ``K_A22``
is its genotyped principal block, and ``K_G`` is the corresponding genomic
matrix, block inversion gives

``K_H^-1 = K_A^-1 + embed(tau * K_G^-1 - omega * K_A22^-1)``.

Indeed, write ``M = tau*K_G^-1 + (1-omega)*K_A22^-1``.  The canonical
builder sets ``K_H22=M^-1`` and preserves the pedigree conditional blocks
through ``K_A12*K_A22^-1``.  Its block inverse therefore differs from
``K_A^-1`` only in the lower-right precision block, by
``M-K_A22^-1 = tau*K_G^-1-omega*K_A22^-1``.  A simultaneous row/column
permutation gives the same embedded correction when genotyped individuals are
not contiguous.

This module applies that identity directly.  It never constructs ``K_H`` (or
``H_D``) merely to invert it, and it can reuse labelled inverse products from
specialized pedigree or genomic kernels.  The identity is intentionally
canonical: no hidden ridge is applied.  Callers that need a regularized model
must make the regularization part of their input matrices and provide inverse
products for those exact inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
import scipy.linalg

from .linalg import (
    DEFAULT_MAX_INVERSE_RESIDUAL,
    InverseResult,
    _validated_max_inverse_residual,
    invert_spd,
    require_inverse_quality,
)
from .validation import normalize_ids, validate_relationship_matrix

FallbackStrategy = Literal["raise"]
SingleStepInverseKind = Literal["H_inverse", "H_D_inverse"]
ComponentInverseMethod = Literal[
    "cholesky",
    "woodbury",
    "pinv",
    "henderson",
    "provided",
    "unused",
]
ComponentInverseSource = Literal["computed", "provided", "unused"]
_METRIC_BLOCK_SIZE = 512
_SCATTER_SLAB_ROWS = 512


@dataclass(frozen=True, slots=True)
class ComponentInverseDiagnostics:
    """Provenance and available diagnostics for one inverse component.

    Raw arrays supplied by a caller have ``method="provided"`` and unknown
    rank/residual fields.  Structured :class:`~qgmatrix.linalg.InverseResult`
    inputs preserve their numerical diagnostics without recomputing an
    expensive matrix product.
    """

    source: ComponentInverseSource
    method: ComponentInverseMethod
    lambda_reg: float | None
    fallback_used: bool | None
    rank: int | None
    residual_frobenius: float | None
    residual_max: float | None


@dataclass(frozen=True, slots=True)
class SingleStepInverseDiagnostics:
    """Component-level evidence for a direct single-step inverse.

    There is deliberately no claimed whole-matrix identity residual here:
    evaluating one would require constructing the full ``H`` matrix and would
    defeat this optimized path.
    """

    base_inverse: ComponentInverseDiagnostics
    genomic_inverse: ComponentInverseDiagnostics
    base_subset_inverse: ComponentInverseDiagnostics
    fallback: FallbackStrategy | None
    fallback_used: bool
    correction_frobenius: float
    correction_max: float


@dataclass(frozen=True, slots=True)
class SingleStepInverseResult:
    """A labelled direct inverse of ``H`` or ``H_D``."""

    inverse: np.ndarray
    ids: list[str]
    kind: SingleStepInverseKind
    genotyped_ids: list[str]
    genotyped_indices: tuple[int, ...]
    tau: float
    omega: float
    max_residual: float
    diagnostics: SingleStepInverseDiagnostics


def _finite_real(value: Any, name: str, *, nonnegative: bool = False) -> float:
    """Normalize one public real-valued option without accepting booleans."""

    if (
        isinstance(value, (bool, np.bool_))
        or not np.isscalar(value)
        or not np.isrealobj(value)
    ):
        raise TypeError(f"{name} 必须是有限实数")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} 必须是有限实数") from exc
    if not np.isfinite(normalized):
        raise ValueError(f"{name} 必须是有限实数")
    if nonnegative and normalized < 0:
        raise ValueError(f"{name} 必须是有限非负实数")
    return normalized


def _validated_kind(kind: str) -> SingleStepInverseKind:
    if not isinstance(kind, str):
        raise TypeError("kind 必须是 'H_inverse' 或 'H_D_inverse'")
    if kind not in {"H_inverse", "H_D_inverse"}:
        raise ValueError("kind 必须是 'H_inverse' 或 'H_D_inverse'")
    return kind  # type: ignore[return-value]


def _validated_fallback(fallback: str) -> FallbackStrategy:
    if not isinstance(fallback, str):
        raise TypeError("fallback 必须是 'raise'")
    if fallback != "raise":
        raise ValueError(
            "direct single-step inverse requires exact component inverses and "
            "does not support fallback='pinv'; build H/H_D first and use the "
            "generic inverse API when a Moore-Penrose result is intended"
        )
    return "raise"


def _component_diagnostics(
    result: Any | None,
    *,
    source: ComponentInverseSource,
) -> ComponentInverseDiagnostics:
    """Reduce a generic inverse result to serializable component evidence."""

    if result is None:
        return ComponentInverseDiagnostics(
            source=source,
            method="provided",
            lambda_reg=None,
            fallback_used=None,
            rank=None,
            residual_frobenius=None,
            residual_max=None,
        )
    method = getattr(result, "method", None)
    if method not in {"cholesky", "woodbury", "pinv", "henderson"}:
        raise ValueError(f"provided inverse diagnostics method is invalid: {method!r}")
    return ComponentInverseDiagnostics(
        source=source,
        method=method,
        lambda_reg=getattr(result, "lambda_reg", None),
        fallback_used=getattr(result, "fallback_used", None),
        rank=getattr(result, "rank", None),
        residual_frobenius=getattr(result, "residual_frobenius", None),
        residual_max=getattr(result, "residual_max", None),
    )


def _unused_component_diagnostics() -> ComponentInverseDiagnostics:
    """Describe a component skipped because its formula coefficient is zero."""

    return ComponentInverseDiagnostics(
        source="unused",
        method="unused",
        lambda_reg=None,
        fallback_used=None,
        rank=None,
        residual_frobenius=None,
        residual_max=None,
    )


def _require_component_quality(
    diagnostics: ComponentInverseDiagnostics,
    dimension: int,
    max_residual: float,
    *,
    name: str,
) -> None:
    """Apply the residual gate when structured component evidence exists."""

    residuals = (diagnostics.residual_frobenius, diagnostics.residual_max)
    if residuals == (None, None):
        return
    if residuals[0] is None or residuals[1] is None:
        raise ValueError(f"{name} 的逆矩阵残差诊断不完整")
    require_inverse_quality(
        diagnostics,  # type: ignore[arg-type]
        dimension,
        max_residual,
        matrix_name=name,
    )


def _embedded_diagnostics(value: Any) -> Any | None:
    """Find structured inverse diagnostics without importing the high-level API."""

    if isinstance(value, InverseResult):
        return value
    diagnostics = getattr(value, "diagnostics", None)
    required = ("method", "rank", "residual_frobenius", "residual_max")
    return diagnostics if all(hasattr(diagnostics, name) for name in required) else None


def _inverse_array(value: Any, name: str) -> np.ndarray:
    """Extract an inverse array from ndarray or a structured inverse product."""

    if isinstance(value, InverseResult):
        return value.inverse
    # High-level RelationshipMatrix objects expose ``inverse`` as a method;
    # prefer their numeric ``matrix`` attribute before testing inverse products.
    if hasattr(value, "matrix"):
        return np.asarray(value.matrix)
    if hasattr(value, "inverse") and not callable(value.inverse):
        return np.asarray(value.inverse)
    try:
        return np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} 必须是逆矩阵数组或带 inverse/matrix 的逆产物") from exc


def _product_ids(
    value: Any,
    ids: Sequence[Any] | None,
    *,
    default_ids: Sequence[Any] | None,
    name: str,
) -> list[str]:
    """Resolve product labels and reject disagreement with embedded labels."""

    embedded = getattr(value, "ids", None)
    if ids is None:
        ids = embedded if embedded is not None else default_ids
    elif embedded is not None:
        explicit = normalize_ids(ids, matrix_name=name)
        embedded_normalized = normalize_ids(embedded, matrix_name=name)
        if explicit != embedded_normalized:
            raise ValueError(f"{name} 的显式 IDs 与逆产物内嵌 IDs 顺序不一致")
        return explicit
    if ids is None:
        raise TypeError(f"{name} 必须提供 IDs，或使用带 ids 属性的逆产物")
    return normalize_ids(ids, matrix_name=name)


def _coerce_inverse_product(
    value: Any,
    ids: Sequence[Any] | None,
    *,
    default_ids: Sequence[Any] | None,
    name: str,
    symmetry_tol: float,
) -> tuple[np.ndarray, list[str], ComponentInverseDiagnostics]:
    """Validate one provided inverse and retain diagnostics when available."""

    integrity_check = getattr(value, "_assert_matrix_integrity", None)
    if callable(integrity_check):
        integrity_check()
    product_ids = _product_ids(value, ids, default_ids=default_ids, name=name)
    array, normalized_ids = validate_relationship_matrix(
        _inverse_array(value, name),
        product_ids,
        matrix_name=name,
        symmetry_rtol=0.0,
        symmetry_atol=symmetry_tol,
    )
    result = _embedded_diagnostics(value)
    component_lambda = getattr(result, "lambda_reg", 0.0)
    if result is not None and component_lambda != 0:
        raise ValueError(
            f"{name} 使用了 lambda_reg={component_lambda}；"
            "直接 single-step 逆仅接受与输入矩阵完全对应的 canonical 逆"
        )
    if result is not None and getattr(result, "method", None) == "pinv":
        raise ValueError(
            f"{name} 是 Moore-Penrose pseudo-inverse；直接 single-step "
            "恒等式只接受真正可逆分量"
        )
    return array, normalized_ids, _component_diagnostics(result, source="provided")


def _require_invertible_mixed_precision(
    genomic_inverse: np.ndarray,
    base_subset_inverse: np.ndarray,
    *,
    tau: float,
    omega: float,
    genomic_diagnostics: ComponentInverseDiagnostics,
    subset_diagnostics: ComponentInverseDiagnostics,
) -> None:
    """Reject scaling for which the canonical target block is not SPD.

    For non-negative coefficients with at least one positive term, SPD follows
    directly from the component contract.  Other finite scaling choices can
    still be valid, so verify their smaller genotyped precision block with a
    Cholesky factorization instead of imposing an unnecessarily narrow range.
    """

    pedigree_weight = 1.0 - omega
    certified_spd = all(
        diagnostics.method in {"cholesky", "woodbury", "henderson"}
        for diagnostics in (genomic_diagnostics, subset_diagnostics)
    )
    if (
        certified_spd
        and tau >= 0.0
        and pedigree_weight >= 0.0
        and (tau > 0.0 or pedigree_weight > 0.0)
    ):
        return
    mixed = np.array(genomic_inverse, dtype=np.float64, copy=True)
    with np.errstate(over="raise", invalid="raise"):
        try:
            mixed *= tau
            mixed += pedigree_weight * base_subset_inverse
        except FloatingPointError as exc:
            raise ValueError("tau/omega 对当前逆矩阵数值尺度过大") from exc
    try:
        scipy.linalg.cholesky(
            mixed,
            lower=True,
            overwrite_a=True,
            check_finite=False,
        )
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "tau*genomic_inverse + (1-omega)*base_subset_inverse 必须正定；"
            "当前缩放不能定义可逆的 canonical H/H_D"
        ) from exc


def _require_spd_if_untrusted(
    matrix: np.ndarray,
    diagnostics: ComponentInverseDiagnostics,
    *,
    name: str,
) -> None:
    """Validate an unstructured supplied component before using an SPD proof."""

    if diagnostics.method != "provided":
        return
    try:
        scipy.linalg.cholesky(matrix, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"未带诊断的 {name} 必须正定") from exc


def _align_genotyped_ids(
    base_ids: Sequence[Any], genomic_ids: Sequence[Any]
) -> tuple[list[str], list[str], list[str], list[int], list[int]]:
    """Align a genomic subset to pedigree order and reject every unknown ID."""

    normalized_base = normalize_ids(base_ids, matrix_name="base")
    normalized_genomic = normalize_ids(genomic_ids, matrix_name="genomic")
    base_map = {
        individual_id: index for index, individual_id in enumerate(normalized_base)
    }
    unknown = [value for value in normalized_genomic if value not in base_map]
    if unknown:
        preview = ", ".join(repr(value) for value in unknown[:5])
        if len(unknown) > 5:
            preview += ", ..."
        raise ValueError(f"genomic 中的个体必须全部存在于 base 中；未找到: {preview}")

    genomic_map = {
        individual_id: index for index, individual_id in enumerate(normalized_genomic)
    }
    genomic_set = set(normalized_genomic)
    common_ids = [value for value in normalized_base if value in genomic_set]
    base_indices = [base_map[value] for value in common_ids]
    genomic_indices = [genomic_map[value] for value in common_ids]
    return (
        normalized_base,
        normalized_genomic,
        common_ids,
        base_indices,
        genomic_indices,
    )


def _same_id_set(actual: Sequence[str], expected: Sequence[str], name: str) -> None:
    """Require exact membership; order is handled separately."""

    actual_set = set(actual)
    expected_set = set(expected)
    if actual_set == expected_set and len(actual) == len(expected):
        return
    missing = [value for value in expected if value not in actual_set]
    extra = [value for value in actual if value not in expected_set]
    details: list[str] = []
    if missing:
        details.append(f"缺少 {missing[:5]!r}")
    if extra:
        details.append(f"多出 {extra[:5]!r}")
    raise ValueError(f"{name} 的 IDs 必须与目标 IDs 完全一致；" + "，".join(details))


def _reorder_square(
    matrix: np.ndarray,
    current_ids: Sequence[str],
    target_ids: Sequence[str],
    *,
    name: str,
) -> np.ndarray:
    """Return a square matrix in target order, copying only when reordered."""

    _same_id_set(current_ids, target_ids, name)
    if list(current_ids) == list(target_ids):
        return matrix
    index = {
        individual_id: position for position, individual_id in enumerate(current_ids)
    }
    order = [index[individual_id] for individual_id in target_ids]
    return matrix[np.ix_(order, order)]


def _matrix_magnitude_metrics(matrix: np.ndarray) -> tuple[float, float]:
    """Return Frobenius/max magnitudes with bounded temporary blocks."""

    frobenius = 0.0
    maximum = 0.0
    for row_start in range(0, matrix.shape[0], _METRIC_BLOCK_SIZE):
        row_stop = min(row_start + _METRIC_BLOCK_SIZE, matrix.shape[0])
        for col_start in range(0, matrix.shape[1], _METRIC_BLOCK_SIZE):
            col_stop = min(col_start + _METRIC_BLOCK_SIZE, matrix.shape[1])
            block = matrix[row_start:row_stop, col_start:col_stop]
            # BLAS nrm2-style scaling avoids overflow from explicitly squaring
            # every large-but-finite component.
            block_norm = float(np.linalg.norm(block.reshape(-1)))
            frobenius = float(np.hypot(frobenius, block_norm))
            maximum = max(maximum, float(np.max(np.abs(block), initial=0.0)))
    return frobenius, maximum


def _symmetrize_in_place(matrix: np.ndarray) -> None:
    """Average accepted round-off asymmetry using bounded block temporaries."""

    size = matrix.shape[0]
    for row_start in range(0, size, _METRIC_BLOCK_SIZE):
        row_stop = min(row_start + _METRIC_BLOCK_SIZE, size)
        for col_start in range(row_start, size, _METRIC_BLOCK_SIZE):
            col_stop = min(col_start + _METRIC_BLOCK_SIZE, size)
            upper = matrix[row_start:row_stop, col_start:col_stop]
            lower_transpose = matrix[col_start:col_stop, row_start:row_stop].T
            average = upper * 0.5 + lower_transpose * 0.5
            upper[...] = average
            if row_start != col_start:
                lower_transpose[...] = average


def _assemble_aligned(
    base_inverse: np.ndarray,
    genomic_inverse: np.ndarray | None,
    base_subset_inverse: np.ndarray | None,
    base_indices: Sequence[int],
    *,
    tau: float,
    omega: float,
    consume_base: bool = False,
    consume_genomic: bool = False,
    consume_subset: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Apply the canonical correction without a second full-matrix temporary."""

    component_dtypes = [base_inverse.dtype, np.dtype(np.float64)]
    if genomic_inverse is not None:
        component_dtypes.append(genomic_inverse.dtype)
    if base_subset_inverse is not None:
        component_dtypes.append(base_subset_inverse.dtype)
    work_dtype = np.result_type(*component_dtypes)
    result = (
        base_inverse
        if consume_base
        and base_inverse.dtype == work_dtype
        and base_inverse.flags.writeable
        else np.array(base_inverse, dtype=work_dtype, copy=True)
    )
    if tau == 0.0 and omega == 0.0:
        _symmetrize_in_place(result)
        return result, 0.0, 0.0
    if tau != 0.0:
        if genomic_inverse is None:
            raise RuntimeError("internal error: genomic inverse is required")
        correction = (
            genomic_inverse
            if consume_genomic
            and genomic_inverse.dtype == work_dtype
            and genomic_inverse.flags.writeable
            else np.array(genomic_inverse, dtype=work_dtype, copy=True)
        )
    else:
        if base_subset_inverse is None:
            raise RuntimeError("internal error: base-subset inverse is required")
        correction = (
            base_subset_inverse
            if consume_subset
            and base_subset_inverse.dtype == work_dtype
            and base_subset_inverse.flags.writeable
            else np.array(base_subset_inverse, dtype=work_dtype, copy=True)
        )
    try:
        with np.errstate(over="raise", invalid="raise"):
            if tau != 0.0:
                correction *= tau
            else:
                correction *= -omega
            # Slab-wise subtraction keeps the temporary bounded at
            # _SCATTER_SLAB_ROWS x m instead of either one dense m x m
            # temporary or one interpreter dispatch per row.
            if tau != 0.0 and omega != 0.0:
                if base_subset_inverse is None:
                    raise RuntimeError(
                        "internal error: base-subset inverse is required"
                    )
                for slab_start in range(0, correction.shape[0], _SCATTER_SLAB_ROWS):
                    slab_stop = min(
                        slab_start + _SCATTER_SLAB_ROWS, correction.shape[0]
                    )
                    correction[slab_start:slab_stop] -= (
                        omega * base_subset_inverse[slab_start:slab_stop]
                    )
    except FloatingPointError as exc:
        raise ValueError("tau/omega 对当前逆矩阵数值尺度过大") from exc
    _symmetrize_in_place(correction)
    correction_frobenius, correction_max = _matrix_magnitude_metrics(correction)

    # Slab-wise indexed writes bound the gather/scatter temporary at
    # _SCATTER_SLAB_ROWS x m while removing the previous one-dispatch-per-row
    # loop over ``result[base_row, target_columns] += correction[local_row]``.
    target_columns = np.asarray(base_indices, dtype=np.intp)
    try:
        with np.errstate(over="raise", invalid="raise"):
            for slab_start in range(0, len(base_indices), _SCATTER_SLAB_ROWS):
                slab_stop = min(slab_start + _SCATTER_SLAB_ROWS, len(base_indices))
                slab_rows = np.asarray(
                    base_indices[slab_start:slab_stop], dtype=np.intp
                )
                result[np.ix_(slab_rows, target_columns)] += correction[
                    slab_start:slab_stop
                ]
    except FloatingPointError as exc:
        raise ValueError("single-step 逆修正超出浮点数值范围") from exc
    _symmetrize_in_place(result)
    return result, correction_frobenius, correction_max


def assemble_single_step_inverse(
    base_inverse: Any,
    base_ids: Sequence[Any] | None,
    genomic_inverse: Any | None,
    genomic_ids: Sequence[Any] | None,
    base_subset_inverse: Any | None,
    base_subset_ids: Sequence[Any] | None,
    *,
    tau: float = 1.0,
    omega: float = 1.0,
    kind: SingleStepInverseKind = "H_inverse",
    symmetry_tol: float = 1e-10,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
) -> SingleStepInverseResult:
    """Assemble a direct single-step inverse from three inverse products.

    ``base_subset_inverse`` must represent the principal ``K_A22`` block, not
    the corresponding block sliced from ``K_A^-1``.  The three ID sequences
    may use different orders; all components are explicitly aligned by label.
    Raw arrays are accepted, while structured products carrying ``ids`` and
    ``diagnostics`` preserve that metadata automatically.  A zero-weighted
    inverse value is ignored, although genomic IDs are still required to
    identify the embedded block.
    """

    normalized_kind = _validated_kind(kind)
    normalized_tau = _finite_real(tau, "tau")
    normalized_omega = _finite_real(omega, "omega")
    if normalized_tau == 0.0 and normalized_omega >= 1.0:
        raise ValueError(
            "tau=0 requires omega<1 so the canonical genotyped precision "
            "block remains positive definite"
        )
    normalized_tolerance = _finite_real(symmetry_tol, "symmetry_tol", nonnegative=True)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    base_array, normalized_base, base_diagnostics = _coerce_inverse_product(
        base_inverse,
        base_ids,
        default_ids=None,
        name="base_inverse",
        symmetry_tol=normalized_tolerance,
    )
    if normalized_tau == 0.0:
        genomic_array = None
        normalized_genomic = _product_ids(
            genomic_inverse,
            genomic_ids,
            default_ids=None,
            name="genomic_inverse",
        )
        genomic_diagnostics = _unused_component_diagnostics()
    else:
        (
            genomic_array,
            normalized_genomic,
            genomic_diagnostics,
        ) = _coerce_inverse_product(
            genomic_inverse,
            genomic_ids,
            default_ids=None,
            name="genomic_inverse",
            symmetry_tol=normalized_tolerance,
        )
    (
        normalized_base,
        _,
        common_ids,
        base_indices,
        _,
    ) = _align_genotyped_ids(normalized_base, normalized_genomic)
    aligned_genomic = (
        None
        if genomic_array is None
        else _reorder_square(
            genomic_array,
            normalized_genomic,
            common_ids,
            name="genomic_inverse",
        )
    )
    skip_subset_inverse = normalized_omega == 0.0 and normalized_tau >= 0.0
    if skip_subset_inverse:
        aligned_subset = None
        subset_diagnostics = _unused_component_diagnostics()
    else:
        subset_array, normalized_subset, subset_diagnostics = _coerce_inverse_product(
            base_subset_inverse,
            base_subset_ids,
            default_ids=None,
            name="base_subset_inverse",
            symmetry_tol=normalized_tolerance,
        )
        aligned_subset = _reorder_square(
            subset_array,
            normalized_subset,
            common_ids,
            name="base_subset_inverse",
        )
    _require_component_quality(
        base_diagnostics,
        len(normalized_base),
        residual_tolerance,
        name="base_inverse",
    )
    if normalized_tau != 0.0:
        _require_component_quality(
            genomic_diagnostics,
            len(common_ids),
            residual_tolerance,
            name="genomic_inverse",
        )
    if not skip_subset_inverse:
        _require_component_quality(
            subset_diagnostics,
            len(common_ids),
            residual_tolerance,
            name="base_subset_inverse",
        )
    if normalized_tau == 0.0:
        if aligned_subset is not None:
            _require_spd_if_untrusted(
                aligned_subset,
                subset_diagnostics,
                name="base_subset_inverse",
            )
    elif skip_subset_inverse:
        assert aligned_genomic is not None
        _require_spd_if_untrusted(
            aligned_genomic,
            genomic_diagnostics,
            name="genomic_inverse",
        )
    else:
        assert aligned_genomic is not None
        assert aligned_subset is not None
        _require_invertible_mixed_precision(
            aligned_genomic,
            aligned_subset,
            tau=normalized_tau,
            omega=normalized_omega,
            genomic_diagnostics=genomic_diagnostics,
            subset_diagnostics=subset_diagnostics,
        )
    inverse, correction_frobenius, correction_max = _assemble_aligned(
        base_array,
        aligned_genomic,
        aligned_subset,
        base_indices,
        tau=normalized_tau,
        omega=normalized_omega,
    )
    inverse, result_ids = validate_relationship_matrix(
        inverse,
        normalized_base,
        matrix_name=normalized_kind,
        symmetry_rtol=0.0,
        symmetry_atol=normalized_tolerance,
    )
    component_values = (base_diagnostics, genomic_diagnostics, subset_diagnostics)
    return SingleStepInverseResult(
        inverse=inverse,
        ids=result_ids,
        kind=normalized_kind,
        genotyped_ids=common_ids,
        genotyped_indices=tuple(base_indices),
        tau=normalized_tau,
        omega=normalized_omega,
        max_residual=residual_tolerance,
        diagnostics=SingleStepInverseDiagnostics(
            base_inverse=base_diagnostics,
            genomic_inverse=genomic_diagnostics,
            base_subset_inverse=subset_diagnostics,
            fallback=None,
            fallback_used=any(item.fallback_used is True for item in component_values),
            correction_frobenius=correction_frobenius,
            correction_max=correction_max,
        ),
    )


def _computed_inverse(
    matrix: np.ndarray,
    *,
    fallback: FallbackStrategy,
    symmetry_tol: float,
) -> tuple[np.ndarray, ComponentInverseDiagnostics]:
    """Run the shared strict Cholesky kernel for one canonical component."""

    result = invert_spd(
        matrix,
        lambda_reg=0.0,
        fallback=fallback,
        symmetry_tol=symmetry_tol,
    )
    return result.inverse, _component_diagnostics(result, source="computed")


def _provided_for_expected_ids(
    value: Any,
    ids: Sequence[Any] | None,
    expected_ids: Sequence[str],
    *,
    name: str,
    symmetry_tol: float,
) -> tuple[np.ndarray, ComponentInverseDiagnostics]:
    """Validate and reorder a provided inverse product to source-matrix order."""

    matrix, product_ids, diagnostics = _coerce_inverse_product(
        value,
        ids,
        default_ids=expected_ids,
        name=name,
        symmetry_tol=symmetry_tol,
    )
    return (
        _reorder_square(matrix, product_ids, expected_ids, name=name),
        diagnostics,
    )


def build_single_step_inverse(
    base_matrix: np.ndarray,
    base_ids: Sequence[Any],
    genomic_matrix: np.ndarray,
    genomic_ids: Sequence[Any],
    *,
    tau: float = 1.0,
    omega: float = 1.0,
    fallback: FallbackStrategy = "raise",
    symmetry_tol: float = 1e-10,
    base_inverse: Any | None = None,
    base_inverse_ids: Sequence[Any] | None = None,
    genomic_inverse: Any | None = None,
    genomic_inverse_ids: Sequence[Any] | None = None,
    base_subset_inverse: Any | None = None,
    base_subset_inverse_ids: Sequence[Any] | None = None,
    kind: SingleStepInverseKind = "H_inverse",
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
) -> SingleStepInverseResult:
    """Build ``H^-1`` or ``H_D^-1`` without constructing the source matrix.

    Missing inverse components are computed with the shared strict Cholesky
    kernel.  Moore-Penrose component inverses are deliberately rejected:
    substituting them into the block formula does not generally produce the
    Moore-Penrose inverse of H.  Supplied components can be raw arrays,
    :class:`~qgmatrix.linalg.InverseResult` objects, genomic inverse results,
    or labelled high-level matrix products.

    No ``lambda_reg`` argument is provided on purpose.  The historical
    positive-ridge ``H`` builder modifies two blocks in a way for which this
    canonical identity is not its exact inverse.
    """

    normalized_kind = _validated_kind(kind)
    normalized_tau = _finite_real(tau, "tau")
    normalized_omega = _finite_real(omega, "omega")
    if normalized_tau == 0.0 and normalized_omega >= 1.0:
        raise ValueError(
            "tau=0 requires omega<1 so the canonical genotyped precision "
            "block remains positive definite"
        )
    normalized_fallback = _validated_fallback(fallback)
    normalized_tolerance = _finite_real(symmetry_tol, "symmetry_tol", nonnegative=True)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    base_name = "A" if normalized_kind == "H_inverse" else "D_A"
    genomic_name = "G" if normalized_kind == "H_inverse" else "D_G"
    base_array, normalized_base = validate_relationship_matrix(
        base_matrix,
        base_ids,
        matrix_name=base_name,
        symmetry_rtol=0.0,
        symmetry_atol=normalized_tolerance,
    )
    genomic_array, normalized_genomic = validate_relationship_matrix(
        genomic_matrix,
        genomic_ids,
        matrix_name=genomic_name,
        symmetry_rtol=0.0,
        symmetry_atol=normalized_tolerance,
    )
    (
        normalized_base,
        normalized_genomic,
        common_ids,
        base_indices,
        _,
    ) = _align_genotyped_ids(normalized_base, normalized_genomic)

    if base_inverse is None:
        base_inverse_array, base_diagnostics = _computed_inverse(
            base_array,
            fallback=normalized_fallback,
            symmetry_tol=normalized_tolerance,
        )
    else:
        base_inverse_array, base_diagnostics = _provided_for_expected_ids(
            base_inverse,
            base_inverse_ids,
            normalized_base,
            name=f"{base_name}_inverse",
            symmetry_tol=normalized_tolerance,
        )

    if normalized_tau == 0.0:
        genomic_inverse_array = None
        genomic_diagnostics = _unused_component_diagnostics()
    elif genomic_inverse is None:
        genomic_inverse_array, genomic_diagnostics = _computed_inverse(
            genomic_array,
            fallback=normalized_fallback,
            symmetry_tol=normalized_tolerance,
        )
    else:
        genomic_inverse_array, genomic_diagnostics = _provided_for_expected_ids(
            genomic_inverse,
            genomic_inverse_ids,
            normalized_genomic,
            name=f"{genomic_name}_inverse",
            symmetry_tol=normalized_tolerance,
        )

    skip_subset_inverse = normalized_omega == 0.0 and normalized_tau >= 0.0
    if skip_subset_inverse:
        base_subset_inverse_array = None
        subset_diagnostics = _unused_component_diagnostics()
    elif base_subset_inverse is None:
        base_subset = base_array[np.ix_(base_indices, base_indices)]
        base_subset_inverse_array, subset_diagnostics = _computed_inverse(
            base_subset,
            fallback=normalized_fallback,
            symmetry_tol=normalized_tolerance,
        )
    else:
        base_subset_inverse_array, subset_diagnostics = _provided_for_expected_ids(
            base_subset_inverse,
            base_subset_inverse_ids,
            common_ids,
            name=f"{base_name}22_inverse",
            symmetry_tol=normalized_tolerance,
        )

    _require_component_quality(
        base_diagnostics,
        len(normalized_base),
        residual_tolerance,
        name=f"{base_name}_inverse",
    )
    if normalized_tau != 0.0:
        _require_component_quality(
            genomic_diagnostics,
            len(common_ids),
            residual_tolerance,
            name=f"{genomic_name}_inverse",
        )
    if not skip_subset_inverse:
        _require_component_quality(
            subset_diagnostics,
            len(common_ids),
            residual_tolerance,
            name=f"{base_name}22_inverse",
        )

    aligned_genomic_inverse = (
        None
        if genomic_inverse_array is None
        else _reorder_square(
            genomic_inverse_array,
            normalized_genomic,
            common_ids,
            name=f"{genomic_name}_inverse",
        )
    )
    if normalized_tau == 0.0:
        if base_subset_inverse_array is not None:
            _require_spd_if_untrusted(
                base_subset_inverse_array,
                subset_diagnostics,
                name=f"{base_name}22_inverse",
            )
    elif skip_subset_inverse:
        assert aligned_genomic_inverse is not None
        _require_spd_if_untrusted(
            aligned_genomic_inverse,
            genomic_diagnostics,
            name=f"{genomic_name}_inverse",
        )
    else:
        assert aligned_genomic_inverse is not None
        assert base_subset_inverse_array is not None
        _require_invertible_mixed_precision(
            aligned_genomic_inverse,
            base_subset_inverse_array,
            tau=normalized_tau,
            omega=normalized_omega,
            genomic_diagnostics=genomic_diagnostics,
            subset_diagnostics=subset_diagnostics,
        )
    inverse, correction_frobenius, correction_max = _assemble_aligned(
        base_inverse_array,
        aligned_genomic_inverse,
        base_subset_inverse_array,
        base_indices,
        tau=normalized_tau,
        omega=normalized_omega,
        consume_base=base_inverse is None,
        consume_genomic=genomic_inverse is None and genomic_inverse_array is not None,
        consume_subset=(
            base_subset_inverse is None and base_subset_inverse_array is not None
        ),
    )
    inverse, result_ids = validate_relationship_matrix(
        inverse,
        normalized_base,
        matrix_name=normalized_kind,
        symmetry_rtol=0.0,
        symmetry_atol=normalized_tolerance,
    )
    components = (base_diagnostics, genomic_diagnostics, subset_diagnostics)
    return SingleStepInverseResult(
        inverse=inverse,
        ids=result_ids,
        kind=normalized_kind,
        genotyped_ids=common_ids,
        genotyped_indices=tuple(base_indices),
        tau=normalized_tau,
        omega=normalized_omega,
        max_residual=residual_tolerance,
        diagnostics=SingleStepInverseDiagnostics(
            base_inverse=base_diagnostics,
            genomic_inverse=genomic_diagnostics,
            base_subset_inverse=subset_diagnostics,
            fallback=normalized_fallback,
            fallback_used=any(item.fallback_used is True for item in components),
            correction_frobenius=correction_frobenius,
            correction_max=correction_max,
        ),
    )


__all__ = [
    "ComponentInverseDiagnostics",
    "SingleStepInverseDiagnostics",
    "SingleStepInverseResult",
    "assemble_single_step_inverse",
    "build_single_step_inverse",
]
