"""Direct dense inverses for pedigree additive relationship matrices.

For a parent-before-offspring pedigree, the numerator relationship matrix has
the factorization ``A = T D T'``.  ``T`` propagates parental breeding values
and ``D`` contains Mendelian-sampling variances.  Henderson's construction
therefore gives ``A^-1 = (I-P)' D^-1 (I-P)`` without a dense factorization.

The public result is nevertheless a complete dense matrix: downstream tools
can save or consume every entry.  The tabular ``A`` work buffer is used only
to obtain the exact parental inbreeding coefficients required by the current
package definition, then recycled in place for ``A^-1``.  This keeps peak
matrix storage at one dense output buffer and changes the numerical work from
cubic factorization to quadratic pedigree recursion plus output writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from . import _accel
from .linalg import (
    DEFAULT_MAX_INVERSE_RESIDUAL,
    _validated_max_inverse_residual,
    require_inverse_quality,
)
from .pedigree import build_a_matrix_tabular, renumber_pedigree
from .validation import validate_relationship_matrix

HENDERSON_A_INVERSE_POLICY = "henderson-t-prime-d-inverse-t-v1"
_RESIDUAL_COLUMN_BLOCK_SIZE = 256


@dataclass(frozen=True, slots=True)
class PedigreeAdditiveInverseDiagnostics:
    """Numerical evidence for a direct Henderson ``A^-1`` construction."""

    method: Literal["henderson"]
    rank: int
    residual_frobenius: float
    residual_max: float
    mendelian_variance_min: float
    mendelian_variance_max: float


@dataclass(frozen=True, slots=True)
class PedigreeAdditiveInverseMetadata:
    """Serializable pedigree and construction provenance for ``A^-1``."""

    policy: str
    output_order: Literal["renumbered-parent-before-offspring"]
    input_individual_count: int
    completed_parent_count: int
    individual_count: int
    founder_count: int
    single_known_parent_count: int
    two_known_parent_count: int
    inbred_individual_count: int


@dataclass(frozen=True, slots=True)
class PedigreeAdditiveInverseResult:
    """Complete labelled ``A^-1`` plus diagnostics and provenance."""

    inverse: np.ndarray
    ids: list[str]
    diagnostics: PedigreeAdditiveInverseDiagnostics
    metadata: PedigreeAdditiveInverseMetadata
    max_residual: float


def _parent_indices(pedigree: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return integer sire/dam indices for a normalized ordered pedigree."""

    ids = pedigree["ID"].tolist()
    id_map = {individual_id: index for index, individual_id in enumerate(ids)}
    id_map["0"] = -1
    sires = pedigree["Sire"].map(id_map).to_numpy(dtype=np.intp)
    dams = pedigree["Dam"].map(id_map).to_numpy(dtype=np.intp)
    return sires, dams


def _mendelian_variances(
    inbreeding: np.ndarray,
    sires: np.ndarray,
    dams: np.ndarray,
    ids: list[str],
) -> np.ndarray:
    """Compute Henderson's exact Mendelian-sampling diagonal ``D``.

    With zero, one, or two known parents the diagonal is respectively
    ``1``, ``0.75 - 0.25 F_parent``, or
    ``0.5 - 0.25 (F_sire + F_dam)``.  These parental inbreeding coefficients
    come from the same tabular ``A`` implementation that defines this package's
    additive relationship matrix.
    """

    variances = np.ones(len(ids), dtype=np.float64)
    known_sire = sires != -1
    known_dam = dams != -1
    both_known = known_sire & known_dam
    single_known = known_sire ^ known_dam
    if single_known.any():
        single_parent = np.where(known_sire, sires, dams)
        variances[single_known] = 0.75 - 0.25 * inbreeding[single_parent[single_known]]
    if both_known.any():
        variances[both_known] = 0.5 - 0.25 * (
            inbreeding[sires[both_known]] + inbreeding[dams[both_known]]
        )
    invalid = ~np.isfinite(variances) | (variances <= 0.0)
    if invalid.any():
        index = int(np.flatnonzero(invalid)[0])
        raise ValueError(
            "Henderson A inverse requires every Mendelian-sampling "
            f"variance to be finite and positive; individual {ids[index]!r} "
            f"has d={float(variances[index])!r}"
        )
    return variances


def _accumulate_inverse(
    inverse: np.ndarray,
    sires: np.ndarray,
    dams: np.ndarray,
    variances: np.ndarray,
) -> None:
    """Fill ``inverse`` with ``(I-P)' D^-1 (I-P)`` in place."""

    if _accel.henderson_inverse(sires, dams, variances, out=inverse):
        return

    inverse.fill(0.0)
    for individual, (sire, dam, variance) in enumerate(
        zip(sires, dams, variances, strict=True)
    ):
        # A repeated sire/dam is unusual but accepted by the pedigree module.
        # Combining duplicate coefficients first makes the outer product obey
        # the exact row of I-P in that case as well.
        coefficients = {individual: 1.0}
        if sire != -1:
            coefficients[int(sire)] = coefficients.get(int(sire), 0.0) - 0.5
        if dam != -1:
            coefficients[int(dam)] = coefficients.get(int(dam), 0.0) - 0.5

        weight = 1.0 / variance
        terms = tuple(coefficients.items())
        for row_position, (row, row_coefficient) in enumerate(terms):
            inverse[row, row] += weight * row_coefficient * row_coefficient
            for column, column_coefficient in terms[row_position + 1 :]:
                contribution = weight * row_coefficient * column_coefficient
                inverse[row, column] += contribution
                inverse[column, row] += contribution


def _apply_additive_operator(
    values: np.ndarray,
    sires: np.ndarray,
    dams: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    """Apply ``A = T D T'`` using pedigree recurrences in quadratic work."""

    native_result = _accel.tdt_operator(values, sires, dams, variances)
    if native_result is not None:
        return native_result

    result = np.array(values, dtype=np.float64, copy=True, order="C")

    # T' values = (I-P)^-T values.  Backward propagation implements the
    # triangular solve without materializing T or another dense pedigree matrix.
    for individual in range(len(sires) - 1, -1, -1):
        sire = sires[individual]
        dam = dams[individual]
        if sire != -1:
            result[sire] += 0.5 * result[individual]
        if dam != -1:
            result[dam] += 0.5 * result[individual]

    result *= variances[:, None]

    # T values = (I-P)^-1 values.  Parent-before-offspring ordering makes the
    # corresponding forward propagation valid, including repeated parents.
    for individual, (sire, dam) in enumerate(zip(sires, dams, strict=True)):
        if sire != -1:
            result[individual] += 0.5 * result[sire]
        if dam != -1:
            result[individual] += 0.5 * result[dam]
    return result


def _structured_inverse_residuals(
    inverse: np.ndarray,
    sires: np.ndarray,
    dams: np.ndarray,
    variances: np.ndarray,
) -> tuple[float, float]:
    """Measure ``A @ inverse - I`` without rebuilding or multiplying by A."""

    size = inverse.shape[0]
    squared_frobenius = 0.0
    residual_max = 0.0
    for start in range(0, size, _RESIDUAL_COLUMN_BLOCK_SIZE):
        stop = min(start + _RESIDUAL_COLUMN_BLOCK_SIZE, size)
        residual = _apply_additive_operator(
            inverse[:, start:stop],
            sires,
            dams,
            variances,
        )
        residual[np.arange(start, stop), np.arange(stop - start)] -= 1.0
        if not np.all(np.isfinite(residual)):
            raise FloatingPointError(
                "Henderson A inverse residual contains non-finite values"
            )
        squared_frobenius += float(np.sum(residual * residual, dtype=np.float64))
        residual_max = max(
            residual_max,
            float(np.max(np.abs(residual), initial=0.0)),
        )
    if not np.isfinite(squared_frobenius):
        raise FloatingPointError(
            "Henderson A inverse residual computation is not finite"
        )
    return float(np.sqrt(squared_frobenius)), residual_max


def build_a_inverse_from_pedigree(
    pedigree_df: pd.DataFrame,
    *,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
) -> PedigreeAdditiveInverseResult:
    """Construct a complete exact dense ``A^-1`` from an arbitrary row order.

    Missing parents are completed and all individuals are placed in the
    deterministic parent-before-offspring order produced by
    :func:`qgmatrix.pedigree.renumber_pedigree`.  Returned IDs always use that
    order.  The inverse is Henderson's direct construction for precisely the
    tabular ``A`` defined by :func:`qgmatrix.pedigree.build_a_matrix_tabular`.
    """

    residual_tolerance = _validated_max_inverse_residual(max_residual)
    if not isinstance(pedigree_df, pd.DataFrame):
        raise TypeError("pedigree_df must be a pandas DataFrame")

    input_individual_count = len(pedigree_df)
    ordered = renumber_pedigree(pedigree_df)
    additive, source_ids = build_a_matrix_tabular(ordered)
    additive, ids = validate_relationship_matrix(
        additive,
        source_ids,
        matrix_name="A",
        symmetry_rtol=0.0,
        symmetry_atol=0.0,
    )
    sires, dams = _parent_indices(ordered)
    inbreeding = np.diag(additive).copy() - 1.0
    variances = _mendelian_variances(inbreeding, sires, dams, ids)

    # Recycle the tabular A work buffer: the complete dense output is required,
    # but retaining both A and A^-1 is not.
    inverse = additive
    _accumulate_inverse(inverse, sires, dams, variances)
    inverse, ids = validate_relationship_matrix(
        inverse,
        ids,
        matrix_name="A_inverse",
        symmetry_rtol=0.0,
        symmetry_atol=0.0,
    )
    residual_frobenius, residual_max = _structured_inverse_residuals(
        inverse,
        sires,
        dams,
        variances,
    )

    known_parent_count = (sires != -1).astype(np.int8) + (dams != -1).astype(np.int8)
    diagnostics = PedigreeAdditiveInverseDiagnostics(
        method="henderson",
        rank=len(ids),
        residual_frobenius=residual_frobenius,
        residual_max=residual_max,
        mendelian_variance_min=float(np.min(variances)),
        mendelian_variance_max=float(np.max(variances)),
    )
    residual_tolerance = require_inverse_quality(
        diagnostics,  # type: ignore[arg-type]
        len(ids),
        residual_tolerance,
        matrix_name="A",
    )
    metadata = PedigreeAdditiveInverseMetadata(
        policy=HENDERSON_A_INVERSE_POLICY,
        output_order="renumbered-parent-before-offspring",
        input_individual_count=input_individual_count,
        completed_parent_count=len(ids) - input_individual_count,
        individual_count=len(ids),
        founder_count=int(np.count_nonzero(known_parent_count == 0)),
        single_known_parent_count=int(np.count_nonzero(known_parent_count == 1)),
        two_known_parent_count=int(np.count_nonzero(known_parent_count == 2)),
        inbred_individual_count=int(np.count_nonzero(inbreeding != 0.0)),
    )
    return PedigreeAdditiveInverseResult(
        inverse=inverse,
        ids=ids,
        diagnostics=diagnostics,
        metadata=metadata,
        max_residual=residual_tolerance,
    )


__all__ = [
    "HENDERSON_A_INVERSE_POLICY",
    "PedigreeAdditiveInverseDiagnostics",
    "PedigreeAdditiveInverseMetadata",
    "PedigreeAdditiveInverseResult",
    "build_a_inverse_from_pedigree",
]
