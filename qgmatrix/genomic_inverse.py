"""Exact dense inverses for VanRaden genomic relationship matrices.

Woodbury must operate from the centered genotype factor ``Z``; a materialized
``G`` alone no longer contains that factorization.  This module therefore keeps
the genomic-specific path separate from the generic dense inverse in
``qgmatrix.linalg``.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
import scipy.linalg

from .genomic import (
    MarkerStatistics,
    _build_g_from_prepared,
    _iter_centered_vanraden_blocks,
    _prepare_vanraden_data,
    _require_nonnegative_real,
    _require_positive_block_size,
    _VanRadenData,
)
from .linalg import (
    _RESIDUAL_SAMPLE_COLUMNS,
    DEFAULT_MAX_INVERSE_RESIDUAL,
    InverseResult,
    ResidualCheck,
    _deterministic_column_sample,
    _validated_max_inverse_residual,
    invert_spd,
    require_inverse_quality,
)
from .provenance import (
    GenomicFactorFingerprinter,
    GenotypeSourceCapture,
    capture_genotype_source,
    verify_genotype_source_unchanged,
)
from .validation import validate_relationship_matrix

GInverseRequest = Literal["auto", "cholesky", "woodbury"]
GInverseBackend = Literal["cholesky", "woodbury"]

# Auto policy v1 deliberately requires a strict 2:1 primal-to-dual dimension
# advantage.  The equality boundary stays on Cholesky.  This is conservative
# for a dense inverse because both paths must still produce n**2 output values.
AUTO_G_INVERSE_POLICY = "positive-total-ridge-and-2q-lt-n-v1"
AUTO_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO = 2
_RESIDUAL_COLUMN_BLOCK_SIZE = 256
# The exact operator-residual sweep costs 2*n^2*q flops while the Woodbury
# core costs 3*n*q^2; with the 2q < n selection rule the sweep dominates
# beyond this n*q work threshold, so auto mode samples columns there.
_SAMPLED_RESIDUAL_WORK_THRESHOLD = 1 << 22


@dataclass(frozen=True, slots=True)
class GInverseSelection:
    """Deterministic decision made by :func:`select_g_inverse_method`."""

    requested_method: GInverseRequest
    selected_method: GInverseBackend
    reason: str
    policy: str = AUTO_G_INVERSE_POLICY


@dataclass(frozen=True, slots=True)
class GenomicInverseResult:
    """Low-level result for a G inverse constructed directly from genotypes."""

    inverse: np.ndarray
    ids: list[str]
    diagnostics: InverseResult
    selection: GInverseSelection
    individual_count: int
    marker_count: int
    observed_marker_count: int
    effective_marker_count: int
    scale: float
    bending_val: float
    lambda_reg: float
    total_ridge: float
    source_data_fingerprint: str | None
    source_factor_fingerprint: str
    max_residual: float


def _require_count(value: int, name: str, *, positive: bool) -> int:
    """Validate an integer dimension without accepting booleans."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        qualifier = "正整数" if positive else "非负整数"
        raise TypeError(f"{name} 必须是{qualifier}")
    normalized = int(value)
    if normalized < int(positive):
        qualifier = "正整数" if positive else "非负整数"
        raise ValueError(f"{name} 必须是{qualifier}")
    return normalized


def _require_inverse_method(value: str) -> GInverseRequest:
    """Validate the requested genomic inverse backend."""

    if not isinstance(value, str):
        raise TypeError("inverse_method 必须是 'auto'、'cholesky' 或 'woodbury'")
    if value not in {"auto", "cholesky", "woodbury"}:
        raise ValueError("inverse_method 必须是 'auto'、'cholesky' 或 'woodbury'")
    return value  # type: ignore[return-value]


def _total_ridge(bending_val: float, lambda_reg: float) -> float:
    """Return the finite ridge of the matrix actually inverted."""

    bending = _require_nonnegative_real(bending_val, "bending_val")
    regularization = _require_nonnegative_real(lambda_reg, "lambda_reg")
    total = bending + regularization
    if not np.isfinite(total):
        raise ValueError("bending_val + lambda_reg 必须是有限值")
    return total


def select_g_inverse_method(
    individual_count: int,
    effective_marker_count: int,
    total_ridge: float,
    *,
    inverse_method: GInverseRequest = "auto",
) -> GInverseSelection:
    """Select the exact G-inverse backend using the public auto-v1 boundary.

    An exact inverse requires a positive total ridge because sample centering
    makes raw VanRaden G singular.  Subject to that requirement, ``auto``
    selects Woodbury exactly when
    ``2 * effective_marker_count < individual_count``.  Equality and every
    other dimension ratio use Cholesky; explicit backend requests always win.
    """

    individuals = _require_count(individual_count, "individual_count", positive=True)
    markers = _require_count(
        effective_marker_count, "effective_marker_count", positive=False
    )
    ridge = _require_nonnegative_real(total_ridge, "total_ridge")
    requested = _require_inverse_method(inverse_method)

    if ridge == 0:
        raise ValueError(
            "精确 G 逆要求 bending_val + lambda_reg > 0；"
            "样本中心化的原始 G 必然奇异。需要广义逆时请显式构建 G 后使用 "
            "invert_matrix(..., fallback='pinv')。"
        )
    if requested == "cholesky":
        return GInverseSelection(requested, "cholesky", "explicit_cholesky")
    if requested == "woodbury":
        return GInverseSelection(requested, "woodbury", "explicit_woodbury")
    if AUTO_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO * markers < individuals:
        reason = (
            "zero_dual_dimension"
            if markers == 0
            else "effective_marker_dimension_below_half_individual_dimension"
        )
        return GInverseSelection(requested, "woodbury", reason)
    return GInverseSelection(
        requested,
        "cholesky",
        "effective_marker_dimension_at_or_above_half_individual_dimension",
    )


def _centered_transpose(
    data: _VanRadenData,
    block_size: int,
    factor_fingerprinter: GenomicFactorFingerprinter,
) -> np.ndarray:
    """Materialize only non-zero centered marker columns as ``Z.T``."""

    centered_transpose = np.empty(
        (data.num_effective_markers, data.num_individuals),
        dtype=np.float64,
        order="C",
    )
    cursor = 0
    for _, _, centered in _iter_centered_vanraden_blocks(data, block_size):
        factor_fingerprinter.update(centered)
        block_markers = centered.shape[1]
        centered_transpose[cursor : cursor + block_markers] = centered.T
        cursor += block_markers
    if cursor != data.num_effective_markers:
        raise RuntimeError("内部错误：中心化标记数量与预计算统计不一致")
    return centered_transpose


def _symmetrize_in_place(matrix: np.ndarray, block_size: int = 512) -> None:
    """Remove round-off asymmetry without a second matrix-sized temporary."""

    size = matrix.shape[0]
    for row_start in range(0, size, block_size):
        row_stop = min(row_start + block_size, size)
        for column_start in range(row_start, size, block_size):
            column_stop = min(column_start + block_size, size)
            upper = matrix[row_start:row_stop, column_start:column_stop]
            lower_transpose = matrix[column_start:column_stop, row_start:row_stop].T
            average = upper * 0.5 + lower_transpose * 0.5
            upper[...] = average
            if row_start != column_start:
                lower_transpose[...] = average


def _operator_residuals(
    centered_transpose: np.ndarray,
    scale: float,
    total_ridge: float,
    inverse: np.ndarray,
) -> tuple[float, float]:
    """Measure ``(ZZ'/scale + ridge*I) @ inverse - I`` in bounded blocks."""

    size = inverse.shape[0]
    squared_frobenius = 0.0
    maximum = 0.0
    for start in range(0, size, _RESIDUAL_COLUMN_BLOCK_SIZE):
        stop = min(start + _RESIDUAL_COLUMN_BLOCK_SIZE, size)
        inverse_columns = inverse[:, start:stop]
        projected = centered_transpose @ inverse_columns
        residual = (centered_transpose.T @ projected) / scale
        residual += total_ridge * inverse_columns
        residual[np.arange(start, stop), np.arange(stop - start)] -= 1.0
        squared_frobenius += float(np.sum(np.square(residual)))
        maximum = max(maximum, float(np.max(np.abs(residual), initial=0.0)))
    if not np.isfinite(squared_frobenius):
        raise FloatingPointError("Woodbury inverse residual is not finite")
    return float(np.sqrt(squared_frobenius)), maximum


def _sampled_operator_residuals(
    centered_transpose: np.ndarray,
    scale: float,
    total_ridge: float,
    inverse: np.ndarray,
    sample: np.ndarray,
) -> tuple[float, float]:
    """Estimate operator residuals from a deterministic column sample.

    ``residual_frobenius`` is the unbiased ``n / k`` scaled Frobenius estimate;
    ``residual_max`` covers the sampled columns only (a lower bound).  The
    sampled sweep costs 2*n*q*k flops instead of 2*n^2*q.
    """

    size = inverse.shape[0]
    inverse_columns = inverse[:, sample]
    projected = centered_transpose @ inverse_columns
    residual = (centered_transpose.T @ projected) / scale
    residual += total_ridge * inverse_columns
    residual[sample, np.arange(len(sample))] -= 1.0
    if not np.all(np.isfinite(residual)):
        raise FloatingPointError("Woodbury inverse residual is not finite")
    squared_frobenius = float(np.sum(np.square(residual))) * size / len(sample)
    maximum = float(np.max(np.abs(residual), initial=0.0))
    return float(np.sqrt(squared_frobenius)), maximum


def _woodbury_residual_mode(
    residual_check: str,
    num_individuals: int,
    num_effective_markers: int,
) -> bool:
    """Validate the residual mode and decide sampling for the Woodbury path."""

    if residual_check not in ("auto", "full", "sampled"):
        raise ValueError("residual_check must be 'auto', 'full', or 'sampled'")
    if residual_check == "full":
        return False
    if residual_check == "sampled":
        return num_individuals > _RESIDUAL_SAMPLE_COLUMNS
    return (
        num_individuals * max(num_effective_markers, 1)
        > _SAMPLED_RESIDUAL_WORK_THRESHOLD
    )


def _woodbury_inverse(
    data: _VanRadenData,
    block_size: int,
    total_ridge: float,
    factor_fingerprinter: GenomicFactorFingerprinter,
    *,
    residual_check: ResidualCheck = "auto",
) -> tuple[np.ndarray, float, float]:
    """Construct the full exact inverse without materializing the source G."""

    centered_transpose = _centered_transpose(
        data,
        block_size,
        factor_fingerprinter,
    )
    if data.num_effective_markers == 0:
        inverse = np.zeros(
            (data.num_individuals, data.num_individuals), dtype=np.float64
        )
    else:
        gram = centered_transpose @ centered_transpose.T
        gram.flat[:: data.num_effective_markers + 1] += data.scale * total_ridge
        factor = scipy.linalg.cholesky(
            gram,
            lower=True,
            overwrite_a=True,
            check_finite=False,
        )
        whitened = scipy.linalg.solve_triangular(
            factor,
            centered_transpose,
            lower=True,
            overwrite_b=False,
            check_finite=False,
        )
        inverse = whitened.T @ whitened
        inverse *= -1.0 / total_ridge
        del whitened, factor, gram
    inverse.flat[:: data.num_individuals + 1] += 1.0 / total_ridge
    _symmetrize_in_place(inverse)
    if _woodbury_residual_mode(
        residual_check,
        data.num_individuals,
        data.num_effective_markers,
    ):
        residual_frobenius, residual_max = _sampled_operator_residuals(
            centered_transpose,
            data.scale,
            total_ridge,
            inverse,
            _deterministic_column_sample(data.num_individuals),
        )
    else:
        residual_frobenius, residual_max = _operator_residuals(
            centered_transpose,
            data.scale,
            total_ridge,
            inverse,
        )
    return inverse, residual_frobenius, residual_max


def build_g_inverse_vanraden(
    bed_file: str,
    bending_val: float = 0.01,
    block_size: int = 2048,
    *,
    inverse_method: GInverseRequest = "auto",
    lambda_reg: float = 0.0,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    residual_check: ResidualCheck = "auto",
    _source_capture: GenotypeSourceCapture | None = None,
    _precomputed_statistics: MarkerStatistics | None = None,
) -> GenomicInverseResult:
    """Build an exact dense inverse of a regularized VanRaden G matrix.

    ``residual_check`` selects the identity-residual diagnostic mode for the
    Woodbury path (``"auto"`` samples columns once n*q exceeds 2**22; the
    reported Frobenius value is then an unbiased estimate and the maximum a
    lower bound — see :func:`qgmatrix.linalg.invert_spd`).
    """

    if (
        _precomputed_statistics is not None
        and _precomputed_statistics.variable_markers is None
    ):
        raise ValueError(
            "预计算标记统计缺少变异信息；请用 shared_marker_statistics 生成"
        )

    normalized_block_size = _require_positive_block_size(block_size)
    requested = _require_inverse_method(inverse_method)
    total_ridge = _total_ridge(bending_val, lambda_reg)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    if total_ridge == 0:
        raise ValueError(
            "精确 G 逆要求 bending_val + lambda_reg > 0；样本中心化的原始 G 必然奇异。"
        )
    source_fingerprint, source_state = (
        capture_genotype_source(bed_file)
        if _source_capture is None
        else _source_capture
    )
    data = _prepare_vanraden_data(
        bed_file,
        normalized_block_size,
        precomputed=_precomputed_statistics,
    )
    factor_fingerprinter = GenomicFactorFingerprinter(
        "G",
        data.ids,
        data.scale,
        data.num_effective_markers,
    )
    selection = select_g_inverse_method(
        data.num_individuals,
        data.num_effective_markers,
        total_ridge,
        inverse_method=requested,
    )

    if selection.selected_method == "cholesky":
        genomic = _build_g_from_prepared(
            data,
            _require_nonnegative_real(bending_val, "bending_val"),
            normalized_block_size,
            _factor_fingerprinter=factor_fingerprinter,
        )
        diagnostics = invert_spd(
            genomic,
            lambda_reg=lambda_reg,
            residual_check=residual_check,
        )
        inverse = diagnostics.inverse
    else:
        inverse, residual_frobenius, residual_max = _woodbury_inverse(
            data,
            normalized_block_size,
            total_ridge,
            factor_fingerprinter,
            residual_check=residual_check,
        )
        diagnostics = InverseResult(
            inverse=inverse,
            method="woodbury",
            lambda_reg=_require_nonnegative_real(lambda_reg, "lambda_reg"),
            fallback="raise",
            fallback_used=False,
            rank=data.num_individuals,
            residual_frobenius=residual_frobenius,
            residual_max=residual_max,
        )
    source_factor_fingerprint = factor_fingerprinter.finish()
    residual_tolerance = require_inverse_quality(
        diagnostics,
        data.num_individuals,
        residual_tolerance,
        matrix_name="G",
    )

    inverse, ids = validate_relationship_matrix(
        inverse,
        data.ids,
        matrix_name="G_inverse",
    )
    verify_genotype_source_unchanged(
        bed_file,
        source_state,
        source_fingerprint,
    )
    return GenomicInverseResult(
        inverse=inverse,
        ids=ids,
        diagnostics=diagnostics,
        selection=selection,
        individual_count=data.num_individuals,
        marker_count=data.num_snps,
        observed_marker_count=data.num_observed_markers,
        effective_marker_count=data.num_effective_markers,
        scale=data.scale,
        bending_val=_require_nonnegative_real(bending_val, "bending_val"),
        lambda_reg=_require_nonnegative_real(lambda_reg, "lambda_reg"),
        total_ridge=total_ridge,
        source_data_fingerprint=source_fingerprint,
        source_factor_fingerprint=source_factor_fingerprint,
        max_residual=residual_tolerance,
    )


__all__ = [
    "AUTO_G_INVERSE_POLICY",
    "AUTO_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO",
    "DEFAULT_MAX_INVERSE_RESIDUAL",
    "GInverseSelection",
    "GenomicInverseResult",
    "build_g_inverse_vanraden",
    "select_g_inverse_method",
]
