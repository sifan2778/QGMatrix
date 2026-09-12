"""Validation helpers shared by relationship-matrix entry points."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np

DEFAULT_SYMMETRY_RTOL = 1e-7
DEFAULT_SYMMETRY_ATOL = 1e-10
_VALIDATION_BLOCK_SIZE = 512


def _all_finite_blockwise(array: np.ndarray) -> bool:
    """Scan values without allocating a second matrix-sized boolean array."""

    row_count, column_count = array.shape
    for row_start in range(0, row_count, _VALIDATION_BLOCK_SIZE):
        row_stop = min(row_start + _VALIDATION_BLOCK_SIZE, row_count)
        for column_start in range(0, column_count, _VALIDATION_BLOCK_SIZE):
            column_stop = min(column_start + _VALIDATION_BLOCK_SIZE, column_count)
            if not np.isfinite(
                array[row_start:row_stop, column_start:column_stop]
            ).all():
                return False
    return True


def _first_asymmetric_block(
    array: np.ndarray, *, rtol: float, atol: float
) -> float | None:
    """Return one failing block's maximum asymmetry, or ``None`` if symmetric."""

    size = array.shape[0]
    for row_start in range(0, size, _VALIDATION_BLOCK_SIZE):
        row_stop = min(row_start + _VALIDATION_BLOCK_SIZE, size)
        for column_start in range(row_start, size, _VALIDATION_BLOCK_SIZE):
            column_stop = min(column_start + _VALIDATION_BLOCK_SIZE, size)
            block = array[row_start:row_stop, column_start:column_stop]
            transposed_block = array[column_start:column_stop, row_start:row_stop].T
            if not np.allclose(
                block,
                transposed_block,
                rtol=rtol,
                atol=atol,
                equal_nan=False,
            ):
                return float(np.max(np.abs(block - transposed_block)))
    return None


def normalize_ids(ids: Sequence[Any], *, matrix_name: str = "matrix") -> list[str]:
    """Return canonical string IDs and reject collisions after normalization."""

    if isinstance(ids, (str, bytes, np.str_, np.bytes_)):
        raise TypeError(f"{matrix_name} 的个体 IDs 必须是一维序列")
    try:
        id_values = iter(ids)
    except TypeError as exc:
        raise TypeError(f"{matrix_name} 的个体 IDs 必须是一维序列") from exc

    normalized: list[str] = []
    for value in id_values:
        if np.ndim(value) != 0:
            raise ValueError(f"{matrix_name} 的个体 ID 必须是标量")
        if value is None:
            raise ValueError(f"{matrix_name} 的个体 ID 不能是缺失值或无穷值")
        if isinstance(value, (complex, float, np.number)) and not np.isfinite(value):
            raise ValueError(f"{matrix_name} 的个体 ID 不能是缺失值或无穷值")

        # Catch datetime NaT and nullable scalar sentinels (for example,
        # pandas.NA) without importing pandas into this low-level module.
        try:
            is_missing = bool(value != value)
        except (TypeError, ValueError):
            is_missing = True
        if is_missing:
            raise ValueError(f"{matrix_name} 的个体 ID 不能是缺失值或无穷值")
        if isinstance(value, (bytes, np.bytes_)):
            try:
                value = bytes(value).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"{matrix_name} 的字节 ID 必须使用 UTF-8 编码"
                ) from exc
        normalized.append(str(value).strip())
    if any(not individual_id for individual_id in normalized):
        raise ValueError(f"{matrix_name} 的个体 ID 不能为空")
    duplicates = [
        individual_id
        for individual_id, count in Counter(normalized).items()
        if count > 1
    ]
    if duplicates:
        duplicate_text = ", ".join(repr(value) for value in duplicates[:5])
        if len(duplicates) > 5:
            duplicate_text += ", ..."
        raise ValueError(
            f"{matrix_name} 的个体 ID 在字符串规范化后不唯一: {duplicate_text}"
        )
    return normalized


def validate_relationship_matrix(
    matrix: np.ndarray,
    ids: Sequence[Any],
    *,
    matrix_name: str = "matrix",
    symmetry_rtol: float = DEFAULT_SYMMETRY_RTOL,
    symmetry_atol: float = DEFAULT_SYMMETRY_ATOL,
) -> tuple[np.ndarray, list[str]]:
    """Validate a dense relationship matrix and return it with canonical IDs.

    Validation intentionally does not require positive definiteness: genomic and
    pedigree relationship matrices can legitimately be positive semidefinite.
    Symmetry defaults to ``rtol=1e-7`` and ``atol=1e-10`` and can be overridden
    explicitly by callers handling a known numerical precision.
    """

    array = np.asarray(matrix)
    if array.ndim != 2:
        raise ValueError(f"{matrix_name} 必须是二维矩阵；当前维度为 {array.ndim}")
    if array.shape[0] != array.shape[1]:
        raise ValueError(f"{matrix_name} 必须是方阵；当前形状为 {array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{matrix_name} 不能为空矩阵")

    normalized_tolerances: list[float] = []
    for tolerance, tolerance_name in (
        (symmetry_rtol, "symmetry_rtol"),
        (symmetry_atol, "symmetry_atol"),
    ):
        if (
            isinstance(tolerance, (bool, np.bool_))
            or not np.isscalar(tolerance)
            or not np.isrealobj(tolerance)
        ):
            raise TypeError(f"{tolerance_name} 必须是有限非负实数")
        try:
            normalized_tolerance = float(tolerance)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{tolerance_name} 必须是有限非负实数") from exc
        if not np.isfinite(normalized_tolerance) or normalized_tolerance < 0:
            raise ValueError(f"{tolerance_name} 必须是有限非负实数")
        normalized_tolerances.append(normalized_tolerance)
    symmetry_rtol, symmetry_atol = normalized_tolerances

    normalized_ids = normalize_ids(ids, matrix_name=matrix_name)
    if len(normalized_ids) != array.shape[0]:
        raise ValueError(
            f"{matrix_name} 的 ID 数量 ({len(normalized_ids)}) 与矩阵阶数 "
            f"({array.shape[0]}) 不一致"
        )

    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError(f"{matrix_name} 必须包含实数数值；当前 dtype 为 {array.dtype}")
    if not _all_finite_blockwise(array):
        raise ValueError(f"{matrix_name} 包含 NaN 或无穷值")
    max_asymmetry = _first_asymmetric_block(
        array, rtol=symmetry_rtol, atol=symmetry_atol
    )
    if max_asymmetry is not None:
        raise ValueError(
            f"{matrix_name} 在容差范围内不对称；检测块最大绝对差为 {max_asymmetry:.6g}"
        )
    return array, normalized_ids


__all__ = [
    "DEFAULT_SYMMETRY_ATOL",
    "DEFAULT_SYMMETRY_RTOL",
    "normalize_ids",
    "validate_relationship_matrix",
]
