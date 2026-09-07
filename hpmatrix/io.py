"""Dense matrix and identifier serialization helpers."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ._logging import log
from .validation import normalize_ids, validate_relationship_matrix

_SUPPORTED_SUFFIXES = frozenset({".csv", ".npy", ".npz"})
_NPZ_FORMAT = "HPmatrix"
_NPZ_FORMAT_VERSION = 1


def _require_nonempty_string(value: Any, field_name: str) -> str:
    """Validate a matrix identity field without silently coercing its type."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 必须是非空字符串")
    return value


def _resolve_format(path: str) -> tuple[Path, str]:
    """Return a filesystem path and its normalized, supported suffix."""

    matrix_path = Path(os.fspath(path))
    suffix = matrix_path.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(_SUPPORTED_SUFFIXES))
        raise ValueError(
            f"不支持的矩阵文件格式 {matrix_path.suffix or '<无扩展名>'!r}；"
            f"支持的格式: {supported}"
        )
    return matrix_path, suffix


def _npy_ids_path(matrix_path: Path) -> Path:
    """Return the legacy ``*_ids.npy`` sidecar path for an NPY matrix."""

    return matrix_path.with_name(f"{matrix_path.stem}_ids.npy")


def _ids_array_to_list(ids: np.ndarray, matrix_name: str) -> list[Any]:
    """Convert a serialized ID vector without accepting nested ID arrays."""

    if ids.ndim != 1:
        raise ValueError(f"{matrix_name} 的 IDs 数组必须是一维；当前形状为 {ids.shape}")
    return ids.tolist()


def _ids_sequence_to_list(ids: Sequence[Any], matrix_name: str) -> list[Any]:
    """Materialize a one-dimensional sequence of scalar IDs for validation."""

    if isinstance(ids, (str, bytes, np.str_, np.bytes_)):
        raise ValueError(f"{matrix_name} 的 IDs 必须是一维序列，不能是单个字符串")
    try:
        values = list(ids)
    except TypeError as exc:
        raise ValueError(f"{matrix_name} 的 IDs 必须是一维序列") from exc
    if any(np.ndim(value) != 0 for value in values):
        raise ValueError(f"{matrix_name} 的 IDs 必须是一维标量序列")
    return values


def _serialize_metadata(metadata: Mapping[str, Any] | None, matrix_name: str) -> str:
    """Build safe, pickle-free JSON metadata for a self-contained NPZ."""

    matrix_name = _require_nonempty_string(matrix_name, "matrix_name")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("metadata 必须是映射或 None")
    payload = dict(metadata or {})
    reserved_values = {
        "format": _NPZ_FORMAT,
        "format_version": _NPZ_FORMAT_VERSION,
        "matrix_name": matrix_name,
        "matrix_kind": matrix_name,
    }
    for key, expected in reserved_values.items():
        if key not in payload:
            continue
        actual = payload[key]
        if key in {"matrix_name", "matrix_kind"}:
            _require_nonempty_string(actual, f"metadata {key}")
        if key == "format_version" and (
            isinstance(actual, bool) or not isinstance(actual, int)
        ):
            raise ValueError("metadata format_version 必须是整数 1")
        if actual != expected:
            raise ValueError(
                f"metadata 保留键 {key!r}={actual!r} 与实际值 {expected!r} 冲突"
            )
    payload.update(reserved_values)
    try:
        return json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("metadata 必须包含可序列化为 JSON 的值") from exc


def _load_npy(matrix_path: Path, matrix_name: str) -> tuple[np.ndarray, list[str]]:
    log(f"Loading {matrix_name} from NPY: {matrix_path}")
    # Preserve the legacy failure order: a missing matrix is reported before a
    # missing sidecar when neither path exists.
    matrix = np.load(matrix_path, allow_pickle=False)
    ids_path = _npy_ids_path(matrix_path)
    if not ids_path.exists():
        raise FileNotFoundError(
            f"{matrix_name} 的 NPY 输入缺少配套 IDs 文件: {ids_path}"
        )
    ids_array = np.load(ids_path, allow_pickle=False)
    ids = _ids_array_to_list(ids_array, matrix_name)
    return validate_relationship_matrix(matrix, ids, matrix_name=matrix_name)


def _load_npz(matrix_path: Path, matrix_name: str) -> tuple[np.ndarray, list[str]]:
    log(f"Loading {matrix_name} from NPZ: {matrix_path}")
    with np.load(matrix_path, allow_pickle=False) as archive:
        missing = {"matrix", "ids"}.difference(archive.files)
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"{matrix_name} 的 NPZ 输入缺少必需数组: {missing_text}")
        matrix = archive["matrix"]
        ids = _ids_array_to_list(archive["ids"], matrix_name)
    return validate_relationship_matrix(matrix, ids, matrix_name=matrix_name)


def _load_csv(matrix_path: Path, matrix_name: str) -> tuple[np.ndarray, list[str]]:
    log(f"Reading {matrix_name} CSV: {matrix_path}")
    # pandas disambiguates duplicate headers (for example, ``id`` becomes
    # ``id.1``), which would conceal an invalid relationship-matrix ID.  Read
    # the original header once so validation sees the labels exactly as stored.
    with matrix_path.open(newline="", encoding="utf-8-sig") as csv_file:
        header = next(csv.reader(csv_file), None)
    if header is None or len(header) < 2:
        raise ValueError(f"{matrix_name} 的 CSV 缺少矩阵列标签")
    source_column_ids = header[1:]

    # Force only the first column to text: this preserves an ID such as ``001``
    # without materializing the complete n-by-n numeric matrix as Python strings.
    frame = pd.read_csv(
        matrix_path,
        converters={0: lambda value: value},
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    row_ids = normalize_ids(
        frame.iloc[:, 0].tolist(), matrix_name=f"{matrix_name} 行标签"
    )
    column_ids = normalize_ids(source_column_ids, matrix_name=f"{matrix_name} 列标签")
    if len(column_ids) != frame.shape[1] - 1:
        raise ValueError(f"{matrix_name} 的 CSV 表头与矩阵列数不一致")
    if row_ids != column_ids:
        raise ValueError(f"{matrix_name} 的 CSV 行列标签必须相同且顺序一致")
    try:
        matrix = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{matrix_name} 的 CSV 矩阵单元必须是数值") from exc
    return validate_relationship_matrix(matrix, row_ids, matrix_name=matrix_name)


def load_matrix_with_ids(
    path: str, matrix_name: str = "matrix"
) -> tuple[np.ndarray, list[str]]:
    """Load a validated relationship matrix from CSV, NPY, or NPZ."""

    matrix_path, suffix = _resolve_format(path)
    if suffix == ".npy":
        return _load_npy(matrix_path, matrix_name)
    if suffix == ".npz":
        return _load_npz(matrix_path, matrix_name)
    return _load_csv(matrix_path, matrix_name)


def load_matrix_metadata(path: str) -> dict[str, Any]:
    """Load JSON metadata from an HPmatrix NPZ, or return an empty mapping.

    CSV and NPY deliberately carry no embedded metadata.  An NPZ produced by
    older or third-party code may also omit it; malformed metadata is rejected
    rather than silently ignored.
    """

    matrix_path, suffix = _resolve_format(path)
    if suffix != ".npz":
        return {}
    with np.load(matrix_path, allow_pickle=False) as archive:
        if "metadata" not in archive.files:
            return {}
        serialized = archive["metadata"]
        if serialized.ndim != 0:
            raise ValueError("NPZ metadata 必须是 JSON 字符串标量")
        try:
            metadata = json.loads(str(serialized.item()))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("NPZ metadata 不是有效的 JSON") from exc
    if not isinstance(metadata, dict):
        raise ValueError("NPZ metadata 的 JSON 顶层必须是对象")
    if metadata.get("format") != _NPZ_FORMAT:
        raise ValueError("NPZ metadata 的 format 不是 HPmatrix")
    format_version = metadata.get("format_version")
    if (
        isinstance(format_version, bool)
        or not isinstance(format_version, int)
        or format_version != _NPZ_FORMAT_VERSION
    ):
        raise ValueError(
            f"不支持的 HPmatrix NPZ metadata format_version: {format_version!r}"
        )
    matrix_name = metadata.get("matrix_name")
    matrix_kind = metadata.get("matrix_kind")
    if "matrix_name" in metadata:
        matrix_name = _require_nonempty_string(
            matrix_name, "NPZ metadata 中的 matrix_name"
        )
    if "matrix_kind" in metadata:
        matrix_kind = _require_nonempty_string(
            matrix_kind, "NPZ metadata 中的 matrix_kind"
        )
    if (
        matrix_name is not None
        and matrix_kind is not None
        and matrix_name != matrix_kind
    ):
        raise ValueError(
            "NPZ metadata 中的 matrix_name 与 matrix_kind 相互矛盾: "
            f"{matrix_name!r} != {matrix_kind!r}"
        )
    return metadata


def save_matrix(
    matrix: np.ndarray,
    ids: Sequence[Any],
    filename: str,
    *,
    matrix_name: str = "matrix",
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Save a validated matrix as CSV, NPY plus sidecar, or self-contained NPZ.

    ``metadata`` is embedded as JSON only for NPZ output. Passing it for a
    legacy CSV or NPY output raises instead of silently discarding information.
    """

    matrix_path, suffix = _resolve_format(filename)
    if metadata is not None and suffix != ".npz":
        raise ValueError("metadata 仅支持自包含的 NPZ 格式")
    serialized_metadata = (
        _serialize_metadata(metadata, matrix_name) if suffix == ".npz" else None
    )

    id_values = _ids_sequence_to_list(ids, matrix_name)
    matrix, normalized_ids = validate_relationship_matrix(
        matrix, id_values, matrix_name=matrix_name
    )

    if suffix == ".npy":
        log(f"Saving matrix to NPY: {matrix_path}")
        # File handles prevent NumPy from appending a second, lowercase suffix
        # when callers intentionally use an uppercase ``.NPY`` extension.
        with matrix_path.open("wb") as matrix_file:
            np.save(matrix_file, matrix)
        ids_path = _npy_ids_path(matrix_path)
        log(f"Saving IDs to NPY: {ids_path}")
        with ids_path.open("wb") as ids_file:
            np.save(ids_file, normalized_ids)
        return

    if suffix == ".npz":
        log(f"Saving matrix and IDs to NPZ: {matrix_path}")
        with matrix_path.open("wb") as archive_file:
            np.savez(
                archive_file,
                matrix=matrix,
                ids=np.asarray(normalized_ids, dtype=np.str_),
                metadata=np.asarray(serialized_metadata, dtype=np.str_),
            )
        return

    log(f"Saving matrix to CSV: {matrix_path}")
    pd.DataFrame(matrix, index=normalized_ids, columns=normalized_ids).to_csv(
        matrix_path
    )


__all__ = ["load_matrix_metadata", "load_matrix_with_ids", "save_matrix"]
