"""Genomic additive, dominance, and epistatic relationship matrices."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Iterator, MutableMapping

import numpy as np
import pandas as pd

from ._logging import log
from .linalg import _gram_accumulate_upper, _mirror_upper_triangle
from .provenance import (
    GenomicFactorFingerprinter,
    GenotypeSourceCapture,
    capture_genotype_source,
    verify_genotype_source_unchanged,
)
from .validation import normalize_ids, validate_relationship_matrix

try:  # PLINK support is an optional package extra.
    from pysnptools.snpreader import Bed
except ImportError:  # pragma: no cover - exercised through the public guard
    Bed = None  # type: ignore[assignment]


def _require_bed_reader() -> Any:
    if Bed is None:
        raise ImportError(
            "未安装 pysnptools，无法处理 PLINK 文件；"
            "请运行 `python -m pip install "
            "'quantitative-genetics-matrix-toolkit[plink]'`。"
        )
    return Bed


def _require_positive_block_size(block_size: int) -> int:
    """Return an integer block size or reject an invalid public option."""

    if isinstance(block_size, (bool, np.bool_)) or not isinstance(block_size, Integral):
        raise TypeError("block_size 必须是正整数")
    normalized = int(block_size)
    if normalized <= 0:
        raise ValueError("block_size 必须是正整数")
    return normalized


def _require_nonnegative_real(value: float, name: str) -> float:
    """Validate one finite non-negative numerical option."""

    if (
        isinstance(value, (bool, np.bool_))
        or not np.isscalar(value)
        or not np.isrealobj(value)
    ):
        raise TypeError(f"{name} 必须是有限非负实数")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} 必须是有限非负实数") from exc
    if not np.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{name} 必须是有限非负实数")
    return normalized


def _validate_genotypes(marker_block: np.ndarray, marker_offset: int = 0) -> None:
    """Reject genotype values outside the supported dosage encoding."""

    supported = (
        np.isnan(marker_block)
        | (marker_block == 0)
        | (marker_block == 1)
        | (marker_block == 2)
    )
    if np.all(supported):
        return

    row, column = np.argwhere(~supported)[0]
    value = marker_block[row, column]
    raise ValueError(
        "基因型值只能是 0、1、2 或 NaN；"
        f"个体索引 {row}、SNP 索引 {marker_offset + column} 的值为 {value!r}。"
    )


def _frequency_statistics(
    bed_reader: Any,
    block_size: int,
    *,
    track_variability: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Calculate frequencies and identify observed and non-constant markers."""

    block_size = _require_positive_block_size(block_size)
    num_snps = bed_reader.sid_count
    sum_alleles = np.zeros(num_snps, dtype=np.float64)
    allele_counts = np.zeros(num_snps, dtype=np.int64)
    minimum_dosages = (
        np.full(num_snps, np.inf, dtype=np.float64) if track_variability else None
    )
    maximum_dosages = (
        np.full(num_snps, -np.inf, dtype=np.float64) if track_variability else None
    )
    log(f"正在计算 {num_snps} 个 SNP 的等位基因频率...")

    for start in range(0, num_snps, block_size):
        end = min(start + block_size, num_snps)
        marker_block = bed_reader[:, start:end].read(dtype=np.float64).val
        _validate_genotypes(marker_block, marker_offset=start)
        missing = np.isnan(marker_block)
        observed_values = ~missing
        allele_counts[start:end] = 2 * np.sum(observed_values, axis=0)
        sum_alleles[start:end] = np.nansum(marker_block, axis=0)
        if track_variability:
            assert minimum_dosages is not None
            assert maximum_dosages is not None
            minimum_dosages[start:end] = np.min(
                marker_block,
                axis=0,
                where=observed_values,
                initial=np.inf,
            )
            maximum_dosages[start:end] = np.max(
                marker_block,
                axis=0,
                where=observed_values,
                initial=-np.inf,
            )

    frequencies = np.zeros(num_snps, dtype=np.float64)
    observed = allele_counts > 0
    frequencies[observed] = sum_alleles[observed] / allele_counts[observed]
    # Keep the public frequency result finite for callers while returning the
    # observation mask separately so builders can exclude these markers entirely.
    frequencies[~observed] = 0.5
    variable = None
    if track_variability:
        assert minimum_dosages is not None
        assert maximum_dosages is not None
        variable = observed & (minimum_dosages < maximum_dosages)
    return frequencies, observed, variable


def calculate_allele_frequencies(bed_reader: Any, block_size: int = 2048) -> np.ndarray:
    """Calculate per-marker counted-allele frequencies from a Bed-like reader."""

    frequencies, _, _ = _frequency_statistics(bed_reader, block_size)
    return frequencies


@dataclass(frozen=True, slots=True)
class MarkerStatistics:
    """Per-marker statistics shared across genomic builders.

    A pipeline that builds both ``G`` and ``D_G`` from one PLINK source
    decodes the genotypes once for these statistics instead of once per
    builder (four decode passes collapse to two: statistics plus one build
    pass per matrix).
    """

    frequencies: np.ndarray
    observed_markers: np.ndarray
    variable_markers: np.ndarray | None

    def validate_for(self, num_snps: int) -> None:
        """Reject statistics computed from a different source shape."""

        if (
            self.frequencies.shape != (num_snps,)
            or self.observed_markers.shape != (num_snps,)
            or (
                self.variable_markers is not None
                and self.variable_markers.shape != (num_snps,)
            )
        ):
            raise ValueError(
                f"预计算标记统计与当前 PLINK 源的 SNP 数量 ({num_snps}) 不一致"
            )


def shared_marker_statistics(bed_file: str, block_size: int = 2048) -> MarkerStatistics:
    """Decode one PLINK source once and return its shared marker statistics."""

    bed_reader = _require_bed_reader()(bed_file, count_A1=False)
    frequencies, observed_markers, variable_markers = _frequency_statistics(
        bed_reader,
        _require_positive_block_size(block_size),
        track_variability=True,
    )
    return MarkerStatistics(frequencies, observed_markers, variable_markers)


def _require_positive_scale(scale: float, matrix_name: str) -> None:
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"无法构建 {matrix_name} 矩阵：有效 SNP 均无多态信息，缩放因子为零。"
        )


@dataclass(slots=True)
class _VanRadenData:
    """Validated PLINK source statistics shared by G builders and inverses."""

    bed_reader: Any
    ids: list[str]
    frequencies: np.ndarray
    informative_markers: np.ndarray
    scale: float
    num_individuals: int
    num_snps: int
    num_observed_markers: int

    @property
    def num_effective_markers(self) -> int:
        """Return markers that contribute non-zero VanRaden information."""

        return int(np.count_nonzero(self.informative_markers))


def _prepare_vanraden_data(
    bed_file: str,
    block_size: int,
    *,
    precomputed: MarkerStatistics | None = None,
) -> _VanRadenData:
    """Open and validate one PLINK source and calculate VanRaden statistics."""

    bed_reader = _require_bed_reader()(bed_file, count_A1=False)
    num_individuals = bed_reader.iid_count
    num_snps = bed_reader.sid_count
    ids = normalize_ids(bed_reader.iid[:, 1].tolist(), matrix_name="G")
    log(f"个体数量: {num_individuals}, SNP 数量: {num_snps}")

    if precomputed is not None:
        precomputed.validate_for(num_snps)
        frequencies = precomputed.frequencies
        observed_markers = precomputed.observed_markers
        informative_markers = precomputed.variable_markers
    else:
        frequencies, observed_markers, informative_markers = _frequency_statistics(
            bed_reader,
            block_size,
            track_variability=True,
        )
    assert informative_markers is not None
    scale = float(
        np.sum(2 * frequencies[observed_markers] * (1 - frequencies[observed_markers]))
    )
    _require_positive_scale(scale, "G")
    log(
        "有效多态 SNP 数量: "
        f"{np.count_nonzero(informative_markers)}, "
        f"缩放因子 (sum(2p(1-p))): {scale}"
    )
    return _VanRadenData(
        bed_reader=bed_reader,
        ids=ids,
        frequencies=frequencies,
        informative_markers=informative_markers,
        scale=scale,
        num_individuals=num_individuals,
        num_snps=num_snps,
        num_observed_markers=int(np.count_nonzero(observed_markers)),
    )


def _iter_centered_vanraden_blocks(
    data: _VanRadenData, block_size: int
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield informative, mean-imputed and centered marker blocks."""

    for start in range(0, data.num_snps, block_size):
        end = min(start + block_size, data.num_snps)
        active = data.informative_markers[start:end]
        if not np.any(active):
            continue
        marker_block = data.bed_reader[:, start:end].read(dtype=np.float64).val
        marker_block = marker_block[:, active]
        frequency_block = data.frequencies[start:end][active]
        missing = np.isnan(marker_block)
        centered = marker_block - (2 * frequency_block)
        centered[missing] = 0.0
        yield start, end, centered


def _build_g_from_prepared(
    data: _VanRadenData,
    bending_val: float,
    block_size: int,
    *,
    _factor_fingerprinter: GenomicFactorFingerprinter | None = None,
) -> np.ndarray:
    """Materialize a dense G from already validated VanRaden source data."""

    # F-order accumulator: dsyrk updates only the stored upper triangle, at
    # half the flops and memory traffic of the previous general gemm loop.
    gram = np.zeros(
        (data.num_individuals, data.num_individuals), dtype=np.float64, order="F"
    )
    for start, end, centered in _iter_centered_vanraden_blocks(data, block_size):
        if _factor_fingerprinter is not None:
            _factor_fingerprinter.update(centered)
        _gram_accumulate_upper(gram, centered)
        if (start // block_size) % 5 == 0:
            log(f"G 矩阵构建进度: {end}/{data.num_snps} 个 SNP...")
    genomic = _mirror_upper_triangle(gram)
    del gram
    genomic /= data.scale
    if bending_val > 0:
        genomic.flat[:: data.num_individuals + 1] += bending_val
    return genomic


def _encode_vitezica(marker_block: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Encode Vitezica dominance effects without tiled frequency matrices."""

    complements = 1.0 - frequencies
    encoded = np.empty_like(marker_block, dtype=np.float64)
    encoded[:] = -2 * frequencies**2
    np.copyto(
        encoded,
        2 * frequencies * complements,
        where=marker_block == 1,
    )
    np.copyto(encoded, -2 * complements**2, where=marker_block == 2)
    encoded[np.isnan(marker_block)] = 0.0
    return encoded


def build_g_matrix_vanraden(
    bed_file: str,
    bending_val: float = 0.01,
    block_size: int = 2048,
    *,
    _source_provenance: MutableMapping[str, str] | None = None,
    _source_capture: GenotypeSourceCapture | None = None,
    _precomputed_statistics: MarkerStatistics | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build VanRaden Method 1 ``G`` from a PLINK binary prefix."""

    block_size = _require_positive_block_size(block_size)
    bending_val = _require_nonnegative_real(bending_val, "bending_val")
    source_fingerprint, source_state = (
        capture_genotype_source(bed_file)
        if _source_capture is None
        else _source_capture
    )
    data = _prepare_vanraden_data(
        bed_file,
        block_size,
        precomputed=_precomputed_statistics,
    )
    log(f"开始构建 G 矩阵 (个体数: {data.num_individuals})...")
    factor_fingerprinter = GenomicFactorFingerprinter(
        "G",
        data.ids,
        data.scale,
        data.num_effective_markers,
    )
    matrix = _build_g_from_prepared(
        data,
        bending_val,
        block_size,
        _factor_fingerprinter=factor_fingerprinter,
    )
    factor_fingerprint = factor_fingerprinter.finish()
    verify_genotype_source_unchanged(
        bed_file,
        source_state,
        source_fingerprint,
    )
    if _source_provenance is not None:
        _source_provenance["source_factor_fingerprint"] = factor_fingerprint
        if source_fingerprint is not None:
            _source_provenance["source_data_fingerprint"] = source_fingerprint
    return matrix, data.ids


def build_d_matrix_vitezica(
    bed_file: str,
    block_size: int = 2048,
    bending_val: float = 0.0,
    *,
    _source_provenance: MutableMapping[str, str] | None = None,
    _source_capture: GenotypeSourceCapture | None = None,
    _precomputed_statistics: MarkerStatistics | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build the Vitezica genomic dominance matrix ``D_G``.

    ``bending_val`` applies the same explicit diagonal ridge to both CSV and
    PLINK inputs.  Pass ``bending_val=0.001`` to reproduce the historical CSV
    behavior; the format-independent default returns the unmodified kernel.
    """

    block_size = _require_positive_block_size(block_size)
    bending_val = _require_nonnegative_real(bending_val, "bending_val")
    source_fingerprint, source_state = (
        capture_genotype_source(bed_file)
        if _source_capture is None
        else _source_capture
    )
    if bed_file.casefold().endswith(".csv"):
        matrix, ids, factor_fingerprint = _build_d_matrix_from_csv(
            bed_file,
            bending_val,
        )
    else:
        matrix, ids, factor_fingerprint = _build_d_matrix_from_bed(
            bed_file,
            block_size,
            bending_val,
            _precomputed_statistics=_precomputed_statistics,
        )
    verify_genotype_source_unchanged(
        bed_file,
        source_state,
        source_fingerprint,
    )
    if _source_provenance is not None:
        _source_provenance["source_factor_fingerprint"] = factor_fingerprint
        if source_fingerprint is not None:
            _source_provenance["source_data_fingerprint"] = source_fingerprint
    return matrix, ids


_CSV_MISSING_MARKER_TOKENS = {
    "",
    "NA",
    "N/A",
    "na",
    "n/a",
    "null",
    "NULL",
    "Null",
    "NaN",
    "nan",
    "None",
    "none",
}


def read_genotype_csv(source: str) -> tuple[list[str], np.ndarray]:
    """Read one genotype CSV as (ids, dosage matrix) identically on pandas 2/3.

    pandas 3 applies NA inference before per-column converters, which used to
    turn text IDs such as ``NA`` and ``null`` into missing values.  Reading
    with ``keep_default_na=False`` and ``dtype={0: str}`` keeps every cell
    literal; marker columns are then converted numerically, and a coerced NaN
    is accepted only for recognized missing-marker tokens.
    """

    frame = pd.read_csv(source, dtype={0: str}, keep_default_na=False)
    if frame.shape[1] < 2:
        raise ValueError("基因型 CSV 必须包含一个 ID 列和至少一个 SNP 列。")
    ids = normalize_ids(frame.iloc[:, 0].tolist(), matrix_name="D_G")
    marker_frame = frame.iloc[:, 1:]
    converted = marker_frame.apply(pd.to_numeric, errors="coerce")
    unrecognized = (
        converted.isna().to_numpy()
        & ~marker_frame.isin(_CSV_MISSING_MARKER_TOKENS).to_numpy()
    )
    if unrecognized.any():
        raise ValueError("基因型列必须只包含 0、1、2 或缺失值。")
    markers = converted.to_numpy(dtype=np.float64)
    _validate_genotypes(markers)
    return ids, markers


def _build_d_matrix_from_csv(
    bed_file: str, bending_val: float
) -> tuple[np.ndarray, list[str], str]:
    log("检测到 CSV 格式基因型，切换到 CSV 读取模式...")
    ids, markers = read_genotype_csv(bed_file)
    num_individuals, _ = markers.shape
    observed_counts = np.sum(~np.isnan(markers), axis=0)
    observed_markers = observed_counts > 0
    frequencies = np.full(markers.shape[1], 0.5, dtype=np.float64)
    frequencies[observed_markers] = np.nansum(markers[:, observed_markers], axis=0) / (
        2 * observed_counts[observed_markers]
    )
    complements = 1.0 - frequencies
    scale = np.sum(
        (2 * frequencies[observed_markers] * complements[observed_markers]) ** 2
    )
    _require_positive_scale(scale, "D_G")

    informative_markers = observed_markers & (frequencies > 0.0) & (frequencies < 1.0)
    markers = markers[:, informative_markers]
    frequencies = frequencies[informative_markers]
    encoded = _encode_vitezica(markers, frequencies)
    factor_fingerprinter = GenomicFactorFingerprinter(
        "D_G",
        ids,
        float(scale),
        encoded.shape[1],
    )
    factor_fingerprinter.update(encoded)
    gram = np.zeros((num_individuals, num_individuals), dtype=np.float64, order="F")
    _gram_accumulate_upper(gram, encoded)
    dominance = _mirror_upper_triangle(gram) / scale
    del gram
    if bending_val > 0:
        dominance.flat[:: num_individuals + 1] += bending_val
    return dominance, ids, factor_fingerprinter.finish()


def _build_d_matrix_from_bed(
    bed_file: str,
    block_size: int,
    bending_val: float,
    *,
    _precomputed_statistics: MarkerStatistics | None = None,
) -> tuple[np.ndarray, list[str], str]:
    bed_reader = _require_bed_reader()(bed_file, count_A1=False)
    num_individuals = bed_reader.iid_count
    num_snps = bed_reader.sid_count
    ids = normalize_ids(bed_reader.iid[:, 1].tolist(), matrix_name="D_G")
    log(f"开始构建 D 矩阵 (Vitezica), 个体: {num_individuals}, SNP: {num_snps}")

    if _precomputed_statistics is not None:
        _precomputed_statistics.validate_for(num_snps)
        frequencies = _precomputed_statistics.frequencies
        observed_markers = _precomputed_statistics.observed_markers
    else:
        frequencies, observed_markers, _ = _frequency_statistics(bed_reader, block_size)
    complements = 1.0 - frequencies
    scale = np.sum(
        (2 * frequencies[observed_markers] * complements[observed_markers]) ** 2
    )
    log(f"D 矩阵缩放因子: {scale}")
    _require_positive_scale(scale, "D_G")
    informative_markers = observed_markers & (frequencies > 0.0) & (frequencies < 1.0)
    factor_fingerprinter = GenomicFactorFingerprinter(
        "D_G",
        ids,
        float(scale),
        int(np.count_nonzero(informative_markers)),
    )

    dominance = np.zeros(
        (num_individuals, num_individuals), dtype=np.float64, order="F"
    )
    for start in range(0, num_snps, block_size):
        end = min(start + block_size, num_snps)
        marker_block = bed_reader[:, start:end].read(dtype=np.float64).val
        active = informative_markers[start:end]
        if not np.any(active):
            continue
        marker_block = marker_block[:, active]
        frequency_block = frequencies[start:end][active]
        encoded = _encode_vitezica(marker_block, frequency_block)
        factor_fingerprinter.update(encoded)
        _gram_accumulate_upper(dominance, encoded)
        if (start // block_size) % 5 == 0:
            log(f"D 矩阵构建进度: {end}/{num_snps} 个 SNP...")

    dominance = _mirror_upper_triangle(dominance) / scale
    if bending_val > 0:
        dominance.flat[:: num_individuals + 1] += bending_val
    return dominance, ids, factor_fingerprinter.finish()


def build_e_matrix_hadamard(G_matrix: np.ndarray) -> np.ndarray:
    """Build the additive-by-additive kernel as the Hadamard square of ``G``."""

    array = np.asarray(G_matrix)
    positional_ids = range(array.shape[0]) if array.ndim >= 1 else ()
    array, _ = validate_relationship_matrix(
        array,
        positional_ids,
        matrix_name="G_matrix",
    )
    log("开始构建 E 矩阵 (Hadamard: G # G)...")
    return array * array


__all__ = [
    "MarkerStatistics",
    "build_d_matrix_vitezica",
    "build_e_matrix_hadamard",
    "build_g_matrix_vanraden",
    "calculate_allele_frequencies",
    "shared_marker_statistics",
]
