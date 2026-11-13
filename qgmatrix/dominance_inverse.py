"""Exact dense inverses for Vitezica genomic dominance matrices.

The optimized path keeps the Vitezica dominance factor ``W`` available so
Woodbury can reduce the factorization from the individual dimension to the
effective-marker dimension.  A materialized ``D_G`` alone does not retain that
factorization, so this source-aware operation is intentionally separate from
the generic dense inverse in :mod:`qgmatrix.linalg`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterator, Literal

import numpy as np
import pandas as pd
import scipy.linalg

from ._logging import log
from .genomic import (
    MarkerStatistics,
    _encode_vitezica,
    _frequency_statistics,
    _require_bed_reader,
    _require_nonnegative_real,
    _require_positive_block_size,
    _require_positive_scale,
    _validate_genotypes,
)
from .genomic_inverse import (
    _operator_residuals,
    _require_count,
    _require_inverse_method,
    _sampled_operator_residuals,
    _symmetrize_in_place,
    _total_ridge,
    _woodbury_residual_mode,
)
from .linalg import (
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
from .validation import normalize_ids, validate_relationship_matrix

DGInverseRequest = Literal["auto", "cholesky", "woodbury"]
DGInverseBackend = Literal["cholesky", "woodbury"]
DGSourceFormat = Literal["csv", "plink"]

# Match the conservative G-inverse dimensional policy: both backends must
# produce n**2 output values, so Woodbury is automatic only with a strict 2:1
# primal-to-dual dimension advantage.  Equality stays on Cholesky.
AUTO_DG_INVERSE_POLICY = "vitezica-woodbury-positive-ridge-and-2q-lt-n-v1"
AUTO_DG_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO = 2


@dataclass(frozen=True, slots=True)
class DGInverseSelection:
    """Deterministic backend decision for a Vitezica ``D_G`` inverse."""

    requested_method: DGInverseRequest
    selected_method: DGInverseBackend
    reason: str
    policy: str = AUTO_DG_INVERSE_POLICY


@dataclass(frozen=True, slots=True)
class GenomicDominanceInverseResult:
    """Low-level result for a ``D_G`` inverse constructed from genotypes."""

    inverse: np.ndarray
    ids: list[str]
    diagnostics: InverseResult
    selection: DGInverseSelection
    source_format: DGSourceFormat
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


@dataclass(slots=True)
class _VitezicaData:
    """Validated source statistics shared by both exact inverse backends."""

    bed_reader: Any | None
    csv_markers: np.ndarray | None
    ids: list[str]
    frequencies: np.ndarray
    informative_markers: np.ndarray
    scale: float
    num_individuals: int
    num_snps: int
    num_observed_markers: int
    source_format: DGSourceFormat

    @property
    def num_effective_markers(self) -> int:
        """Return Vitezica factor columns that contain non-zero information."""

        return int(np.count_nonzero(self.informative_markers))


def _normalized_source(source: str | os.PathLike[str]) -> str:
    """Return a text filesystem source accepted by pandas and pysnptools."""

    try:
        normalized = os.fspath(source)
    except TypeError as exc:
        raise TypeError("genotype_source 必须是字符串或路径对象") from exc
    if isinstance(normalized, bytes):
        raise TypeError("genotype_source 必须是字符串或路径对象")
    return normalized


def _informative_vitezica_markers(
    frequencies: np.ndarray, observed_markers: np.ndarray
) -> np.ndarray:
    """Identify non-zero columns of the Vitezica dominance factor."""

    return observed_markers & (frequencies > 0.0) & (frequencies < 1.0)


def _vitezica_scale(
    frequencies: np.ndarray,
    observed_markers: np.ndarray,
) -> float:
    """Return the scale used by the existing ``D_G`` builder."""

    complements = 1.0 - frequencies
    scale = float(
        np.sum((2 * frequencies[observed_markers] * complements[observed_markers]) ** 2)
    )
    _require_positive_scale(scale, "D_G")
    return scale


def _prepare_csv_vitezica_data(source: str) -> _VitezicaData:
    """Read and validate a CSV genotype source once."""

    log("检测到 CSV 格式基因型，准备构建 D_G 逆...")
    frame = pd.read_csv(source, converters={0: lambda value: value})
    if frame.shape[1] < 2:
        raise ValueError("基因型 CSV 必须包含一个 ID 列和至少一个 SNP 列。")
    ids = normalize_ids(frame.iloc[:, 0].tolist(), matrix_name="D_G")
    try:
        markers = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("基因型列必须只包含 0、1、2 或缺失值。") from exc
    _validate_genotypes(markers)

    observed_counts = np.sum(~np.isnan(markers), axis=0)
    observed_markers = observed_counts > 0
    frequencies = np.full(markers.shape[1], 0.5, dtype=np.float64)
    frequencies[observed_markers] = np.nansum(markers[:, observed_markers], axis=0) / (
        2 * observed_counts[observed_markers]
    )
    informative_markers = _informative_vitezica_markers(frequencies, observed_markers)
    scale = _vitezica_scale(frequencies, observed_markers)
    return _VitezicaData(
        bed_reader=None,
        csv_markers=markers,
        ids=ids,
        frequencies=frequencies,
        informative_markers=informative_markers,
        scale=scale,
        num_individuals=markers.shape[0],
        num_snps=markers.shape[1],
        num_observed_markers=int(np.count_nonzero(observed_markers)),
        source_format="csv",
    )


def _prepare_plink_vitezica_data(
    source: str,
    block_size: int,
    *,
    precomputed: MarkerStatistics | None = None,
) -> _VitezicaData:
    """Open and validate a PLINK source and calculate Vitezica statistics."""

    bed_reader = _require_bed_reader()(source, count_A1=False)
    num_individuals = bed_reader.iid_count
    num_snps = bed_reader.sid_count
    ids = normalize_ids(bed_reader.iid[:, 1].tolist(), matrix_name="D_G")
    log(f"准备构建 D_G 逆，个体数量: {num_individuals}, SNP 数量: {num_snps}")
    if precomputed is not None:
        precomputed.validate_for(num_snps)
        frequencies = precomputed.frequencies
        observed_markers = precomputed.observed_markers
    else:
        frequencies, observed_markers, _ = _frequency_statistics(bed_reader, block_size)
    informative_markers = _informative_vitezica_markers(frequencies, observed_markers)
    scale = _vitezica_scale(frequencies, observed_markers)
    return _VitezicaData(
        bed_reader=bed_reader,
        csv_markers=None,
        ids=ids,
        frequencies=frequencies,
        informative_markers=informative_markers,
        scale=scale,
        num_individuals=num_individuals,
        num_snps=num_snps,
        num_observed_markers=int(np.count_nonzero(observed_markers)),
        source_format="plink",
    )


def _prepare_vitezica_data(
    source: str | os.PathLike[str],
    block_size: int,
    *,
    precomputed: MarkerStatistics | None = None,
) -> _VitezicaData:
    """Prepare either supported genotype source with one shared contract."""

    normalized = _normalized_source(source)
    if normalized.casefold().endswith(".csv"):
        return _prepare_csv_vitezica_data(normalized)
    return _prepare_plink_vitezica_data(
        normalized,
        block_size,
        precomputed=precomputed,
    )


def _iter_encoded_vitezica_blocks(
    data: _VitezicaData, block_size: int
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield effective Vitezica factor columns in bounded marker blocks."""

    for start in range(0, data.num_snps, block_size):
        end = min(start + block_size, data.num_snps)
        active = data.informative_markers[start:end]
        if not np.any(active):
            continue
        if data.csv_markers is None:
            assert data.bed_reader is not None
            marker_block = data.bed_reader[:, start:end].read(dtype=np.float64).val
        else:
            marker_block = data.csv_markers[:, start:end]
        marker_block = marker_block[:, active]
        frequencies = data.frequencies[start:end][active]
        yield start, end, _encode_vitezica(marker_block, frequencies)


def _build_d_from_prepared(
    data: _VitezicaData,
    bending_val: float,
    block_size: int,
    *,
    factor_fingerprinter: GenomicFactorFingerprinter,
) -> np.ndarray:
    """Materialize the existing Vitezica ``D_G`` target from prepared data."""

    dominance = np.zeros((data.num_individuals, data.num_individuals), dtype=np.float64)
    for start, end, encoded in _iter_encoded_vitezica_blocks(data, block_size):
        factor_fingerprinter.update(encoded)
        dominance += encoded @ encoded.T
        if (start // block_size) % 5 == 0:
            log(f"D_G 矩阵构建进度: {end}/{data.num_snps} 个 SNP...")
    dominance /= data.scale
    if bending_val > 0:
        dominance.flat[:: data.num_individuals + 1] += bending_val
    return dominance


def _encoded_transpose(
    data: _VitezicaData,
    block_size: int,
    factor_fingerprinter: GenomicFactorFingerprinter,
) -> np.ndarray:
    """Materialize only non-zero Vitezica factor columns as ``W.T``."""

    encoded_transpose = np.empty(
        (data.num_effective_markers, data.num_individuals),
        dtype=np.float64,
        order="C",
    )
    cursor = 0
    for _, _, encoded in _iter_encoded_vitezica_blocks(data, block_size):
        factor_fingerprinter.update(encoded)
        block_markers = encoded.shape[1]
        encoded_transpose[cursor : cursor + block_markers] = encoded.T
        cursor += block_markers
    if cursor != data.num_effective_markers:
        raise RuntimeError("内部错误：Vitezica 有效标记数量与编码因子不一致")
    return encoded_transpose


def _release_prepared_source(data: _VitezicaData) -> None:
    """Drop raw marker/frequency storage before allocating factorization work."""

    data.bed_reader = None
    data.csv_markers = None
    data.frequencies = np.empty(0, dtype=np.float64)
    data.informative_markers = np.empty(0, dtype=np.bool_)


def select_dg_inverse_method(
    individual_count: int,
    effective_marker_count: int,
    total_ridge: float,
    *,
    inverse_method: DGInverseRequest = "auto",
) -> DGInverseSelection:
    """Select the exact ``D_G`` inverse backend with a fixed auto boundary.

    Woodbury requires ``total_ridge > 0``.  ``auto`` therefore selects
    Cholesky when the ridge is zero; a raw Vitezica ``D_G`` can be SPD when its
    factor has full row rank, unlike a sample-centered additive ``G``.  With a
    positive ridge, ``auto`` selects Woodbury exactly when
    ``2 * effective_marker_count < individual_count``.  Equality and larger
    dual dimensions stay on dense Cholesky.
    """

    individuals = _require_count(individual_count, "individual_count", positive=True)
    markers = _require_count(
        effective_marker_count, "effective_marker_count", positive=False
    )
    ridge = _require_nonnegative_real(total_ridge, "total_ridge")
    requested = _require_inverse_method(inverse_method)

    if requested == "cholesky":
        return DGInverseSelection(requested, "cholesky", "explicit_cholesky")
    if requested == "woodbury":
        if ridge == 0:
            raise ValueError(
                "Woodbury D_G 逆要求 bending_val + lambda_reg > 0；"
                "零正则化时请使用 cholesky 或 auto。"
            )
        return DGInverseSelection(requested, "woodbury", "explicit_woodbury")
    if ridge == 0:
        return DGInverseSelection(
            requested,
            "cholesky",
            "zero_total_ridge_requires_cholesky",
        )
    if AUTO_DG_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO * markers < individuals:
        reason = (
            "zero_dual_dimension"
            if markers == 0
            else "effective_marker_dimension_below_half_individual_dimension"
        )
        return DGInverseSelection(requested, "woodbury", reason)
    return DGInverseSelection(
        requested,
        "cholesky",
        "effective_marker_dimension_at_or_above_half_individual_dimension",
    )


def _woodbury_inverse(
    data: _VitezicaData,
    block_size: int,
    total_ridge: float,
    factor_fingerprinter: GenomicFactorFingerprinter,
    *,
    residual_check: ResidualCheck = "auto",
) -> tuple[np.ndarray, float, float]:
    """Construct the full exact inverse without materializing ``D_G``."""

    encoded_transpose = _encoded_transpose(
        data,
        block_size,
        factor_fingerprinter,
    )
    effective_marker_count = data.num_effective_markers
    _release_prepared_source(data)
    if effective_marker_count == 0:
        inverse = np.zeros(
            (data.num_individuals, data.num_individuals), dtype=np.float64
        )
    else:
        dual = encoded_transpose @ encoded_transpose.T
        dual.flat[:: effective_marker_count + 1] += data.scale * total_ridge
        factor = scipy.linalg.cholesky(
            dual,
            lower=True,
            overwrite_a=True,
            check_finite=False,
        )
        whitened = scipy.linalg.solve_triangular(
            factor,
            encoded_transpose,
            lower=True,
            overwrite_b=False,
            check_finite=False,
        )
        inverse = whitened.T @ whitened
        inverse *= -1.0 / total_ridge
        del whitened, factor, dual
    inverse.flat[:: data.num_individuals + 1] += 1.0 / total_ridge
    _symmetrize_in_place(inverse)
    if _woodbury_residual_mode(
        residual_check,
        data.num_individuals,
        effective_marker_count,
    ):
        residual_frobenius, residual_max = _sampled_operator_residuals(
            encoded_transpose,
            data.scale,
            total_ridge,
            inverse,
            _deterministic_column_sample(data.num_individuals),
        )
    else:
        residual_frobenius, residual_max = _operator_residuals(
            encoded_transpose,
            data.scale,
            total_ridge,
            inverse,
        )
    return inverse, residual_frobenius, residual_max


def build_dg_inverse_vitezica(
    genotype_source: str | os.PathLike[str],
    bending_val: float = 0.0,
    block_size: int = 2048,
    *,
    inverse_method: DGInverseRequest = "auto",
    lambda_reg: float = 0.0,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    residual_check: ResidualCheck = "auto",
    _source_capture: GenotypeSourceCapture | None = None,
    _precomputed_statistics: MarkerStatistics | None = None,
) -> GenomicDominanceInverseResult:
    """Build an exact dense inverse of a regularized Vitezica ``D_G`` matrix.

    ``residual_check`` selects the identity-residual diagnostic mode; see
    :func:`qgmatrix.linalg.invert_spd` for the sampling semantics.
    """

    normalized_block_size = _require_positive_block_size(block_size)
    requested = _require_inverse_method(inverse_method)
    total_ridge = _total_ridge(bending_val, lambda_reg)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    if total_ridge == 0 and requested == "woodbury":
        raise ValueError(
            "Woodbury D_G 逆要求 bending_val + lambda_reg > 0；"
            "零正则化时请使用 cholesky 或 auto。"
        )
    bending = _require_nonnegative_real(bending_val, "bending_val")
    regularization = _require_nonnegative_real(lambda_reg, "lambda_reg")
    source_fingerprint, source_state = (
        capture_genotype_source(genotype_source)
        if _source_capture is None
        else _source_capture
    )
    data = _prepare_vitezica_data(
        genotype_source,
        normalized_block_size,
        precomputed=_precomputed_statistics,
    )
    effective_marker_count = data.num_effective_markers
    factor_fingerprinter = GenomicFactorFingerprinter(
        "D_G",
        data.ids,
        data.scale,
        effective_marker_count,
    )
    selection = select_dg_inverse_method(
        data.num_individuals,
        data.num_effective_markers,
        total_ridge,
        inverse_method=requested,
    )

    if selection.selected_method == "cholesky":
        dominance = _build_d_from_prepared(
            data,
            bending,
            normalized_block_size,
            factor_fingerprinter=factor_fingerprinter,
        )
        _release_prepared_source(data)
        try:
            diagnostics = invert_spd(
                dominance,
                lambda_reg=regularization,
                residual_check=residual_check,
            )
        except np.linalg.LinAlgError as exc:
            if total_ridge == 0:
                raise np.linalg.LinAlgError(
                    "Raw D_G is rank-deficient for this genotype source; an exact "
                    "inverse requires positive bending_val or lambda_reg. For an "
                    "intentional Moore-Penrose result, build D_G first and call "
                    "invert_matrix(..., fallback='pinv')."
                ) from exc
            raise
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
            lambda_reg=regularization,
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
        matrix_name="D_G",
    )

    inverse, ids = validate_relationship_matrix(
        inverse,
        data.ids,
        matrix_name="D_G_inverse",
    )
    verify_genotype_source_unchanged(
        genotype_source,
        source_state,
        source_fingerprint,
    )
    return GenomicDominanceInverseResult(
        inverse=inverse,
        ids=ids,
        diagnostics=diagnostics,
        selection=selection,
        source_format=data.source_format,
        individual_count=data.num_individuals,
        marker_count=data.num_snps,
        observed_marker_count=data.num_observed_markers,
        effective_marker_count=effective_marker_count,
        scale=data.scale,
        bending_val=bending,
        lambda_reg=regularization,
        total_ridge=total_ridge,
        source_data_fingerprint=source_fingerprint,
        source_factor_fingerprint=source_factor_fingerprint,
        max_residual=residual_tolerance,
    )


__all__ = [
    "AUTO_DG_INVERSE_POLICY",
    "AUTO_DG_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO",
    "DEFAULT_MAX_INVERSE_RESIDUAL",
    "DGInverseSelection",
    "GenomicDominanceInverseResult",
    "build_dg_inverse_vitezica",
    "select_dg_inverse_method",
]
