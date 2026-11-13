"""Exact dense inverses for pedigree dominance relationship matrices.

For the package's legacy non-inbred ``D_A`` definition, animals with both
known parents can be grouped by their unordered parent pair. Every member of
one such full-sib class has the same relationship to every member of another
class. Consequently ``D_A + lambda_reg * I`` decomposes into a small class-
mean system plus independent within-class contrast eigenspaces. This module
uses that exact structure while still emitting the complete dense inverse
required by downstream software.

This is a full-sib class compression of
:func:`qgmatrix.pedigree.build_d_matrix_from_pedigree`; it is not a
Henderson-style direct construction of a general dominance inverse.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd

from . import _accel
from .linalg import (
    DEFAULT_MAX_INVERSE_RESIDUAL,
    FallbackStrategy,
    InverseResult,
    _validated_max_inverse_residual,
    invert_spd,
    require_inverse_quality,
)
from .pedigree import (
    _validate_matrix_order,
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
)
from .validation import validate_relationship_matrix

DAInverseRequest = Literal["auto", "cholesky", "full_sib"]
DAInverseBackend = Literal["cholesky", "full_sib"]

AUTO_DA_INVERSE_POLICY = "full-sib-compression-2k-lt-n-v1"
AUTO_FULL_SIB_MIN_INDIVIDUAL_TO_CLASS_RATIO = 2
_CLASS_BLOCK_SIZE = 512


@dataclass(frozen=True, slots=True)
class DAInverseSelection:
    """Deterministic structural backend decision for a ``D_A`` inverse."""

    requested_method: DAInverseRequest
    selected_method: DAInverseBackend
    reason: str
    policy: str = AUTO_DA_INVERSE_POLICY


@dataclass(frozen=True, slots=True)
class DAInversePartition:
    """Full-sib classes and analytical isolated rows used by one inverse."""

    parent_pairs: tuple[tuple[str, str], ...]
    member_indices: tuple[tuple[int, ...], ...]
    member_ids: tuple[tuple[str, ...], ...]
    isolated_indices: tuple[int, ...]
    isolated_ids: tuple[str, ...]

    @property
    def full_sib_class_count(self) -> int:
        """Number of unordered, fully known parent-pair classes."""

        return len(self.parent_pairs)

    @property
    def full_parent_individual_count(self) -> int:
        """Number of individuals represented in the class-mean system."""

        return sum(len(indices) for indices in self.member_indices)

    @property
    def isolated_count(self) -> int:
        """Number of rows with a missing sire or dam and no off-diagonal D_A."""

        return len(self.isolated_indices)


@dataclass(frozen=True, slots=True)
class PedigreeDominanceInverseResult:
    """Complete labelled ``D_A`` inverse and its numerical evidence."""

    inverse: np.ndarray
    ids: list[str]
    diagnostics: InverseResult
    selection: DAInverseSelection
    partition: DAInversePartition
    individual_count: int
    full_sib_class_count: int
    isolated_count: int
    lambda_reg: float
    max_residual: float


def _finite_nonnegative_real(value: object, name: str) -> float:
    """Normalize one non-negative real option without accepting booleans."""

    if (
        isinstance(value, (bool, np.bool_))
        or isinstance(value, (str, bytes, np.str_, np.bytes_))
        or not np.isscalar(value)
        or not np.isrealobj(value)
    ):
        raise TypeError(f"{name} must be a finite non-negative real number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a finite non-negative real number") from exc
    if not np.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return normalized


def _require_count(value: int, name: str, *, positive: bool) -> int:
    """Validate a matrix dimension without treating booleans as integers."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        qualifier = "positive" if positive else "non-negative"
        raise TypeError(f"{name} must be a {qualifier} integer")
    normalized = int(value)
    if normalized < int(positive):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return normalized


def _validated_fallback(value: object) -> FallbackStrategy:
    """Return one explicit Cholesky-failure policy."""

    if not isinstance(value, str):
        raise TypeError("fallback must be either 'raise' or 'pinv'")
    if value not in {"raise", "pinv"}:
        raise ValueError("fallback must be either 'raise' or 'pinv'")
    return value  # type: ignore[return-value]


def _validated_inverse_method(value: object) -> DAInverseRequest:
    """Return one supported pedigree-dominance inverse backend request."""

    if not isinstance(value, str):
        raise TypeError("inverse_method must be 'auto', 'cholesky', or 'full_sib'")
    if value not in {"auto", "cholesky", "full_sib"}:
        raise ValueError("inverse_method must be 'auto', 'cholesky', or 'full_sib'")
    return value  # type: ignore[return-value]


def select_da_inverse_method(
    individual_count: int,
    full_sib_class_count: int,
    *,
    inverse_method: DAInverseRequest = "auto",
) -> DAInverseSelection:
    """Select the structural backend with an exact, public auto boundary.

    ``auto`` uses full-sib compression exactly when ``2 * k < n``, where
    ``k`` is the number of distinct unordered parent-pair classes and ``n`` is
    the output order. Equality remains on full dense Cholesky. With no fully
    parented class the result is diagonal and the compressed path is wholly
    analytical.
    """

    individuals = _require_count(individual_count, "individual_count", positive=True)
    classes = _require_count(
        full_sib_class_count, "full_sib_class_count", positive=False
    )
    if classes > individuals:
        raise ValueError("full_sib_class_count cannot exceed individual_count")
    requested = _validated_inverse_method(inverse_method)
    if requested == "cholesky":
        return DAInverseSelection(requested, "cholesky", "explicit_cholesky")
    if requested == "full_sib":
        return DAInverseSelection(requested, "full_sib", "explicit_full_sib")
    if classes == 0:
        return DAInverseSelection(
            requested,
            "full_sib",
            "no_full_sib_classes_diagonal_analytical",
        )
    if AUTO_FULL_SIB_MIN_INDIVIDUAL_TO_CLASS_RATIO * classes < individuals:
        return DAInverseSelection(
            requested,
            "full_sib",
            "full_sib_class_dimension_below_half_individual_dimension",
        )
    return DAInverseSelection(
        requested,
        "cholesky",
        "full_sib_class_dimension_at_or_above_half_individual_dimension",
    )


def _pedigree_partition(pedigree: pd.DataFrame) -> DAInversePartition:
    """Group fully parented animals by an unordered pair of parent IDs."""

    ids = pedigree["ID"].tolist()
    classes: dict[tuple[str, str], list[int]] = {}
    isolated: list[int] = []
    for index, row in enumerate(pedigree.itertuples(index=False)):
        if row.Sire == "0" or row.Dam == "0":
            isolated.append(index)
            continue
        pair = tuple(sorted((row.Sire, row.Dam)))
        classes.setdefault(pair, []).append(index)

    parent_pairs = tuple(classes)
    member_indices = tuple(tuple(classes[pair]) for pair in parent_pairs)
    return DAInversePartition(
        parent_pairs=parent_pairs,
        member_indices=member_indices,
        member_ids=tuple(
            tuple(ids[index] for index in indices) for indices in member_indices
        ),
        isolated_indices=tuple(isolated),
        isolated_ids=tuple(ids[index] for index in isolated),
    )


def _class_relationships(
    additive: np.ndarray,
    parent_pairs: tuple[tuple[str, str], ...],
    id_to_index: dict[str, int],
) -> np.ndarray:
    """Build the k-by-k dominance relationship matrix between classes."""

    class_count = len(parent_pairs)
    sires = np.fromiter(
        (id_to_index[pair[0]] for pair in parent_pairs),
        dtype=np.intp,
        count=class_count,
    )
    dams = np.fromiter(
        (id_to_index[pair[1]] for pair in parent_pairs),
        dtype=np.intp,
        count=class_count,
    )
    relationships = np.empty((class_count, class_count), dtype=np.float64)
    for start in range(0, class_count, _CLASS_BLOCK_SIZE):
        stop = min(start + _CLASS_BLOCK_SIZE, class_count)
        sire_block = sires[start:stop]
        dam_block = dams[start:stop]
        block = additive[np.ix_(sire_block, sires)]
        block *= additive[np.ix_(dam_block, dams)]
        crossed = additive[np.ix_(sire_block, dams)]
        crossed *= additive[np.ix_(dam_block, sires)]
        block += crossed
        relationships[start:stop] = 0.25 * block
    return relationships


def _class_mean_matrix(
    relationships: np.ndarray,
    class_sizes: np.ndarray,
) -> np.ndarray:
    """Build the unregularized class-mean system in an orthonormal basis."""

    roots = np.sqrt(class_sizes.astype(np.float64))
    class_mean = relationships * roots[:, None]
    class_mean *= roots[None, :]
    diagonal = 1.0 + (class_sizes - 1.0) * np.diag(relationships)
    np.fill_diagonal(class_mean, diagonal)
    return class_mean


def _raise_bad_contrast(class_index: int, eigenvalue: float) -> None:
    """Raise the same explicit fallback guidance used by dense inversion."""

    raise np.linalg.LinAlgError(
        "Full-sib compression found a non-positive within-class contrast "
        f"eigenvalue for class {class_index} ({eigenvalue:.6g}); the regularized "
        "D_A matrix is not SPD. Use fallback='pinv' only when a pseudo-inverse "
        "is intended."
    )


def _compressed_residuals(
    class_mean: np.ndarray,
    class_mean_inverse: np.ndarray,
    class_sizes: np.ndarray,
    contrast_eigenvalues: np.ndarray,
    regularization: float,
    isolated_count: int,
) -> tuple[float, float]:
    """Calculate full-matrix residuals in the exact orthogonal decomposition.

    The k-by-k products run through BLAS ``matmul``; the elementwise maximum
    that this loop previously computed with a Python double loop is
    vectorized below, which matters because realistic pedigrees produce
    thousands of full-sib classes.
    """

    class_count = len(class_sizes)
    mean_target = class_mean.copy()
    mean_target.flat[:: class_count + 1] += regularization
    mean_residual = mean_target @ class_mean_inverse
    mean_residual.flat[:: class_count + 1] -= 1.0

    contrast_errors = np.zeros(class_count, dtype=np.float64)
    repeated = class_sizes > 1
    contrast_errors[repeated] = (
        contrast_eigenvalues[repeated] * (1.0 / contrast_eigenvalues[repeated]) - 1.0
    )
    isolated_inverse = 1.0 / (1.0 + regularization)
    isolated_error = (1.0 + regularization) * isolated_inverse - 1.0

    squared_frobenius = float(np.sum(mean_residual * mean_residual))
    squared_frobenius += float(
        np.sum((class_sizes - 1.0) * contrast_errors * contrast_errors)
    )
    squared_frobenius += float(isolated_count * isolated_error * isolated_error)

    roots = np.sqrt(class_sizes.astype(np.float64))
    # Off-diagonal maxima over both triangles in one vectorized pass; the
    # diagonal entries combine class means and within-class contrasts below.
    scaled = np.abs(mean_residual) / (roots[:, None] * roots[None, :])
    diagonal_positions = np.arange(class_count)
    scaled[diagonal_positions, diagonal_positions] = 0.0
    residual_max = max(float(np.max(scaled, initial=0.0)), abs(isolated_error))

    diagonal_means = mean_residual[diagonal_positions, diagonal_positions] / class_sizes
    single = ~repeated
    if single.any():
        residual_max = max(
            residual_max,
            float(np.max(np.abs(diagonal_means[single]), initial=0.0)),
        )
    repeated_means = diagonal_means[repeated]
    repeated_contrasts = contrast_errors[repeated]
    repeated_sizes = class_sizes[repeated]
    within_a = np.abs(
        repeated_means + repeated_contrasts * (1.0 - 1.0 / repeated_sizes)
    )
    within_b = np.abs(repeated_means - repeated_contrasts / repeated_sizes)
    residual_max = max(
        residual_max,
        float(np.max(np.concatenate([within_a, within_b]), initial=0.0)),
    )
    return float(np.sqrt(squared_frobenius)), float(residual_max)


def _expand_compressed_inverse(
    class_mean_inverse: np.ndarray,
    partition: DAInversePartition,
    class_sizes: np.ndarray,
    contrast_eigenvalues: np.ndarray,
    regularization: float,
    individual_count: int,
    *,
    output: np.ndarray | None = None,
) -> np.ndarray:
    """Expand class means and contrasts into the required dense output."""

    if output is None:
        inverse = np.zeros((individual_count, individual_count), dtype=np.float64)
    else:
        if output.shape != (individual_count, individual_count):
            raise RuntimeError("internal error: inverse output buffer has wrong shape")
        inverse = output
        inverse.fill(0.0)
    if not _accel.fullsib_expand(
        class_mean_inverse,
        partition.member_indices,
        class_sizes,
        contrast_eigenvalues,
        out=inverse,
    ):
        _expand_compressed_inverse_reference(
            class_mean_inverse,
            partition,
            class_sizes,
            contrast_eigenvalues,
            inverse,
        )
    if partition.isolated_count:
        isolated = np.asarray(partition.isolated_indices, dtype=np.intp)
        inverse[isolated, isolated] = 1.0 / (1.0 + regularization)
    return inverse


def _expand_compressed_inverse_reference(
    class_mean_inverse: np.ndarray,
    partition: DAInversePartition,
    class_sizes: np.ndarray,
    contrast_eigenvalues: np.ndarray,
    inverse: np.ndarray,
) -> None:
    """Reference expansion loop: the portable fallback for the native kernel."""

    class_count = partition.full_sib_class_count
    for row in range(class_count):
        row_members = np.asarray(partition.member_indices[row], dtype=np.intp)
        for column in range(row + 1, class_count):
            column_members = np.asarray(partition.member_indices[column], dtype=np.intp)
            # Averaging the two numerically equivalent entries preserves exact
            # output symmetry without a second n-by-n temporary.
            mean_inverse = 0.5 * (
                class_mean_inverse[row, column] + class_mean_inverse[column, row]
            )
            value = mean_inverse / np.sqrt(
                float(class_sizes[row] * class_sizes[column])
            )
            inverse[np.ix_(row_members, column_members)] = value
            inverse[np.ix_(column_members, row_members)] = value

        size = int(class_sizes[row])
        diagonal_mean = class_mean_inverse[row, row] / size
        if size == 1:
            inverse[row_members[0], row_members[0]] = diagonal_mean
            continue
        contrast_inverse = 1.0 / contrast_eigenvalues[row]
        within_value = diagonal_mean - contrast_inverse / size
        inverse[np.ix_(row_members, row_members)] = within_value
        inverse[row_members, row_members] += contrast_inverse


def _compressed_inverse(
    pedigree: pd.DataFrame,
    partition: DAInversePartition,
    regularization: float,
    symmetry_tol: float,
) -> tuple[np.ndarray, InverseResult]:
    """Run the exact full-sib class decomposition without materializing D_A."""

    individual_count = len(pedigree)
    class_count = partition.full_sib_class_count
    if class_count == 0:
        inverse = np.eye(individual_count, dtype=np.float64)
        inverse /= 1.0 + regularization
        scalar_error = abs((1.0 + regularization) * inverse[0, 0] - 1.0)
        diagnostics = InverseResult(
            inverse=inverse,
            method="cholesky",
            lambda_reg=regularization,
            fallback="raise",
            fallback_used=False,
            rank=individual_count,
            residual_frobenius=float(scalar_error * np.sqrt(individual_count)),
            residual_max=float(scalar_error),
        )
        return inverse, diagnostics

    additive, additive_ids = build_a_matrix_tabular(pedigree)
    ids = pedigree["ID"].tolist()
    if additive_ids != ids:
        raise RuntimeError("internal error: additive and pedigree ID order differ")
    relationships = _class_relationships(
        additive,
        partition.parent_pairs,
        {individual_id: index for index, individual_id in enumerate(ids)},
    )
    class_sizes = np.fromiter(
        (len(indices) for indices in partition.member_indices),
        dtype=np.int64,
        count=class_count,
    )
    contrast_eigenvalues = 1.0 + regularization - np.diag(relationships)
    for class_index in np.flatnonzero(class_sizes > 1):
        eigenvalue = float(contrast_eigenvalues[class_index])
        if not np.isfinite(eigenvalue) or eigenvalue <= 0.0:
            _raise_bad_contrast(int(class_index), eigenvalue)

    class_mean = _class_mean_matrix(relationships, class_sizes)
    class_result = invert_spd(
        class_mean,
        lambda_reg=regularization,
        fallback="raise",
        symmetry_tol=symmetry_tol,
    )
    inverse = _expand_compressed_inverse(
        class_result.inverse,
        partition,
        class_sizes,
        contrast_eigenvalues,
        regularization,
        individual_count,
        output=additive,
    )
    residual_frobenius, residual_max = _compressed_residuals(
        class_mean,
        class_result.inverse,
        class_sizes,
        contrast_eigenvalues,
        regularization,
        partition.isolated_count,
    )
    diagnostics = InverseResult(
        inverse=inverse,
        method="cholesky",
        lambda_reg=regularization,
        fallback="raise",
        fallback_used=False,
        rank=individual_count,
        residual_frobenius=residual_frobenius,
        residual_max=residual_max,
    )
    return inverse, diagnostics


def _dense_inverse(
    pedigree: pd.DataFrame,
    ids: list[str],
    regularization: float,
    fallback: FallbackStrategy,
    symmetry_tol: float,
) -> tuple[np.ndarray, InverseResult]:
    """Materialize D_A and delegate to the shared dense numerical kernel."""

    dominance, dominance_ids = build_d_matrix_from_pedigree(pedigree)
    if dominance_ids != ids:
        raise RuntimeError("internal error: dominance and pedigree ID order differ")
    diagnostics = invert_spd(
        dominance,
        lambda_reg=regularization,
        fallback=fallback,
        symmetry_tol=symmetry_tol,
    )
    return diagnostics.inverse, diagnostics


def build_da_inverse_from_pedigree(
    pedigree_df: pd.DataFrame,
    *,
    inverse_method: DAInverseRequest = "auto",
    lambda_reg: float = 0.0,
    fallback: FallbackStrategy = "raise",
    symmetry_tol: float = 1e-10,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
) -> PedigreeDominanceInverseResult:
    """Build the complete exact inverse of the package's pedigree ``D_A``.

    ``full_sib`` reduces the factorization order from ``n`` animals to ``k``
    unordered full-parent classes, expands class means and within-class
    contrasts exactly, and solves missing-parent rows analytically. If that
    SPD decomposition fails and ``fallback='pinv'`` is explicit, the function
    materializes the full target and delegates to the shared pseudo-inverse
    kernel so Moore-Penrose semantics remain exact.
    """

    requested = _validated_inverse_method(inverse_method)
    regularization = _finite_nonnegative_real(lambda_reg, "lambda_reg")
    tolerance = _finite_nonnegative_real(symmetry_tol, "symmetry_tol")
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    normalized_fallback = _validated_fallback(fallback)
    if not isinstance(pedigree_df, pd.DataFrame):
        raise TypeError("pedigree_df must be a pandas DataFrame")

    pedigree = _validate_matrix_order(pedigree_df)
    ids = pedigree["ID"].tolist()
    partition = _pedigree_partition(pedigree)
    selection = select_da_inverse_method(
        len(ids),
        partition.full_sib_class_count,
        inverse_method=requested,
    )

    if selection.selected_method == "cholesky":
        inverse, diagnostics = _dense_inverse(
            pedigree,
            ids,
            regularization,
            normalized_fallback,
            tolerance,
        )
    else:
        try:
            inverse, diagnostics = _compressed_inverse(
                pedigree,
                partition,
                regularization,
                tolerance,
            )
        except np.linalg.LinAlgError:
            if normalized_fallback == "raise":
                raise
            inverse, diagnostics = _dense_inverse(
                pedigree,
                ids,
                regularization,
                normalized_fallback,
                tolerance,
            )
            selection = DAInverseSelection(
                requested_method=requested,
                selected_method="cholesky",
                reason="full_sib_spd_failure_used_dense_fallback",
            )

    # The all-analytical path has no numerical backend to carry the user's
    # fallback policy, so normalize it here for consistent public diagnostics.
    if diagnostics.fallback != normalized_fallback:
        diagnostics = InverseResult(
            inverse=inverse,
            method=diagnostics.method,
            lambda_reg=diagnostics.lambda_reg,
            fallback=normalized_fallback,
            fallback_used=diagnostics.fallback_used,
            rank=diagnostics.rank,
            residual_frobenius=diagnostics.residual_frobenius,
            residual_max=diagnostics.residual_max,
        )
    inverse, ids = validate_relationship_matrix(
        inverse,
        ids,
        matrix_name="D_A_inverse",
        symmetry_rtol=0.0,
        symmetry_atol=tolerance,
    )
    if diagnostics.method != "pinv":
        residual_tolerance = require_inverse_quality(
            diagnostics,
            len(ids),
            residual_tolerance,
            matrix_name="D_A",
        )
    return PedigreeDominanceInverseResult(
        inverse=inverse,
        ids=ids,
        diagnostics=diagnostics,
        selection=selection,
        partition=partition,
        individual_count=len(ids),
        full_sib_class_count=partition.full_sib_class_count,
        isolated_count=partition.isolated_count,
        lambda_reg=regularization,
        max_residual=residual_tolerance,
    )


__all__ = [
    "AUTO_DA_INVERSE_POLICY",
    "AUTO_FULL_SIB_MIN_INDIVIDUAL_TO_CLASS_RATIO",
    "DAInversePartition",
    "DAInverseSelection",
    "PedigreeDominanceInverseResult",
    "build_da_inverse_from_pedigree",
    "select_da_inverse_method",
]
