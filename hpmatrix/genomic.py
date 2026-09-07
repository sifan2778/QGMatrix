"""Genomic additive, dominance, and epistatic relationship matrices."""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from ._logging import log
from .validation import normalize_ids, validate_relationship_matrix

try:  # PLINK support is an optional package extra.
    from pysnptools.snpreader import Bed
except ImportError:  # pragma: no cover - exercised through the public guard
    Bed = None  # type: ignore[assignment]


def _require_bed_reader() -> Any:
    if Bed is None:
        raise ImportError(
            "未安装 pysnptools，无法处理 PLINK 文件；"
            "请运行 `python -m pip install 'hpmatrix[plink]'`。"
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
    bed_reader: Any, block_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate frequencies and identify markers having any observations."""

    block_size = _require_positive_block_size(block_size)
    num_snps = bed_reader.sid_count
    sum_alleles = np.zeros(num_snps, dtype=np.float64)
    allele_counts = np.zeros(num_snps, dtype=np.int64)
    log(f"正在计算 {num_snps} 个 SNP 的等位基因频率...")

    for start in range(0, num_snps, block_size):
        end = min(start + block_size, num_snps)
        marker_block = bed_reader[:, start:end].read(dtype=np.float64).val
        _validate_genotypes(marker_block, marker_offset=start)
        missing = np.isnan(marker_block)
        allele_counts[start:end] = 2 * np.sum(~missing, axis=0)
        sum_alleles[start:end] = np.nansum(marker_block, axis=0)

    frequencies = np.zeros(num_snps, dtype=np.float64)
    observed = allele_counts > 0
    frequencies[observed] = sum_alleles[observed] / allele_counts[observed]
    # Keep the public frequency result finite for callers while returning the
    # observation mask separately so builders can exclude these markers entirely.
    frequencies[~observed] = 0.5
    return frequencies, observed


def calculate_allele_frequencies(bed_reader: Any, block_size: int = 2048) -> np.ndarray:
    """Calculate per-marker counted-allele frequencies from a Bed-like reader."""

    frequencies, _ = _frequency_statistics(bed_reader, block_size)
    return frequencies


def _require_positive_scale(scale: float, matrix_name: str) -> None:
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"无法构建 {matrix_name} 矩阵：有效 SNP 均无多态信息，缩放因子为零。"
        )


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
    bed_file: str, bending_val: float = 0.01, block_size: int = 2048
) -> tuple[np.ndarray, list[str]]:
    """Build VanRaden Method 1 ``G`` from a PLINK binary prefix."""

    block_size = _require_positive_block_size(block_size)
    bending_val = _require_nonnegative_real(bending_val, "bending_val")
    bed_reader = _require_bed_reader()(bed_file, count_A1=False)
    num_individuals = bed_reader.iid_count
    num_snps = bed_reader.sid_count
    ids = normalize_ids(bed_reader.iid[:, 1].tolist(), matrix_name="G")
    log(f"个体数量: {num_individuals}, SNP 数量: {num_snps}")

    frequencies, observed_markers = _frequency_statistics(bed_reader, block_size)
    scale = np.sum(
        2 * frequencies[observed_markers] * (1 - frequencies[observed_markers])
    )
    log(f"缩放因子 (sum(2p(1-p))): {scale}")
    _require_positive_scale(scale, "G")
    log(f"开始构建 G 矩阵 (个体数: {num_individuals})...")

    genomic = np.zeros((num_individuals, num_individuals), dtype=np.float64)
    for start in range(0, num_snps, block_size):
        end = min(start + block_size, num_snps)
        marker_block = bed_reader[:, start:end].read(dtype=np.float64).val
        active = observed_markers[start:end]
        if not np.any(active):
            continue
        marker_block = marker_block[:, active]
        frequency_block = frequencies[start:end][active]
        missing = np.isnan(marker_block)
        centered = marker_block - (2 * frequency_block)
        centered[missing] = 0.0
        genomic += np.dot(centered, centered.T)
        if (start // block_size) % 5 == 0:
            log(f"G 矩阵构建进度: {end}/{num_snps} 个 SNP...")

    genomic /= scale
    if bending_val > 0:
        genomic.flat[:: num_individuals + 1] += bending_val

    return genomic, ids


def build_d_matrix_vitezica(
    bed_file: str, block_size: int = 2048, bending_val: float = 0.0
) -> tuple[np.ndarray, list[str]]:
    """Build the Vitezica genomic dominance matrix ``D_G``.

    ``bending_val`` applies the same explicit diagonal ridge to both CSV and
    PLINK inputs.  Pass ``bending_val=0.001`` to reproduce the historical CSV
    behavior; the format-independent default returns the unmodified kernel.
    """

    block_size = _require_positive_block_size(block_size)
    bending_val = _require_nonnegative_real(bending_val, "bending_val")
    if bed_file.casefold().endswith(".csv"):
        return _build_d_matrix_from_csv(bed_file, bending_val)
    return _build_d_matrix_from_bed(bed_file, block_size, bending_val)


def _build_d_matrix_from_csv(
    bed_file: str, bending_val: float
) -> tuple[np.ndarray, list[str]]:
    log("检测到 CSV 格式基因型，切换到 CSV 读取模式...")
    # Force only the ID column to text.  Numeric marker columns then avoid a
    # second full string representation, while the converter preserves IDs
    # such as ``001``, ``NA`` and ``null`` before missing-value inference.
    frame = pd.read_csv(bed_file, converters={0: lambda value: value})
    if frame.shape[1] < 2:
        raise ValueError("基因型 CSV 必须包含一个 ID 列和至少一个 SNP 列。")
    ids = normalize_ids(frame.iloc[:, 0].tolist(), matrix_name="D_G")
    try:
        markers = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("基因型列必须只包含 0、1、2 或缺失值。") from error
    _validate_genotypes(markers)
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

    markers = markers[:, observed_markers]
    frequencies = frequencies[observed_markers]
    encoded = _encode_vitezica(markers, frequencies)
    dominance = np.dot(encoded, encoded.T) / scale
    if bending_val > 0:
        dominance.flat[:: num_individuals + 1] += bending_val
    return dominance, ids


def _build_d_matrix_from_bed(
    bed_file: str, block_size: int, bending_val: float
) -> tuple[np.ndarray, list[str]]:

    bed_reader = _require_bed_reader()(bed_file, count_A1=False)
    num_individuals = bed_reader.iid_count
    num_snps = bed_reader.sid_count
    ids = normalize_ids(bed_reader.iid[:, 1].tolist(), matrix_name="D_G")
    log(f"开始构建 D 矩阵 (Vitezica), 个体: {num_individuals}, SNP: {num_snps}")

    frequencies, observed_markers = _frequency_statistics(bed_reader, block_size)
    complements = 1.0 - frequencies
    scale = np.sum(
        (2 * frequencies[observed_markers] * complements[observed_markers]) ** 2
    )
    log(f"D 矩阵缩放因子: {scale}")
    _require_positive_scale(scale, "D_G")

    dominance = np.zeros((num_individuals, num_individuals), dtype=np.float64)
    for start in range(0, num_snps, block_size):
        end = min(start + block_size, num_snps)
        marker_block = bed_reader[:, start:end].read(dtype=np.float64).val
        active = observed_markers[start:end]
        if not np.any(active):
            continue
        marker_block = marker_block[:, active]
        frequency_block = frequencies[start:end][active]
        encoded = _encode_vitezica(marker_block, frequency_block)
        dominance += np.dot(encoded, encoded.T)
        if (start // block_size) % 5 == 0:
            log(f"D 矩阵构建进度: {end}/{num_snps} 个 SNP...")

    dominance /= scale
    if bending_val > 0:
        dominance.flat[:: num_individuals + 1] += bending_val
    return dominance, ids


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
    "build_d_matrix_vitezica",
    "build_e_matrix_hadamard",
    "build_g_matrix_vanraden",
    "calculate_allele_frequencies",
]
