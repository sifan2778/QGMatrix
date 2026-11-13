"""Deterministic provenance fingerprints for reusable matrix products."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import re
from collections.abc import Iterator
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np
import pandas as pd

_MATRIX_ROW_BLOCK_SIZE = 256
_FILE_CHUNK_SIZE = 4 * 1024 * 1024
GenotypeSourceState = tuple[tuple[str, int, int, int, int, int], ...]
GenotypeSourceCapture = tuple[str | None, GenotypeSourceState | None]

# Integrity policy.  Every artifact still computes its initial fingerprint
# seal and every genotype source its initial content hash; the flag below
# only controls the per-reuse re-verification passes (dense matrix re-hash
# and full-file re-hash), which cost more than the numerical work they
# guard at large n.  Relaxed mode is always an explicit opt-in.
_INTEGRITY_REVERIFY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qgmatrix_integrity_reverify", default=True
)


def integrity_reverify_enabled() -> bool:
    """Return whether per-reuse integrity re-verification passes are active."""

    return _INTEGRITY_REVERIFY.get()


@contextlib.contextmanager
def relaxed_integrity_checks() -> Iterator[None]:
    """Skip per-reuse re-verification passes inside this context.

    Initial captures, constructor fingerprint seals, and cheap structural
    checks (metadata/kind/provenance consistency, file identity by stat
    state) still run.  Only the O(n^2) dense re-hash and the full genotype
    file re-hash are skipped.  Use this for in-process pipelines whose
    artifacts nobody else can have mutated between construction and use.
    """

    token = _INTEGRITY_REVERIFY.set(False)
    try:
        yield
    finally:
        _INTEGRITY_REVERIFY.reset(token)


_SHA256_FINGERPRINT = re.compile(r"^sha256:[0-9a-f]{64}$")

# These identifiers are part of the reusable-artifact contract.  Changing a
# mathematical definition or missing-value convention requires a new value so
# an inverse built under the old semantics cannot be silently reused.
MATRIX_DEFINITION_POLICIES: Final[dict[str, str]] = {
    "A": "a-tabular-parental-relationship-v1",
    "D_A": "da-noninbred-fullsib-diagonal-one-v1",
    "G": "g-vanraden1-observed-frequency-mean-imputation-v1",
    "D_G": "dg-vitezica-observed-frequency-missing-zero-v1",
    "E": "e-additive-by-additive-hadamard-v1",
    "H": "h-martini-conditional-block-v1",
    "H_D": "hd-martini-conditional-block-v1",
}
VERIFIED_PROVENANCE_STATUS: Final = "verified-builder-v1"
UNVERIFIED_PROVENANCE_STATUS: Final = "unverified-user-artifact-v1"


def _update_text(digest: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "little"))
    digest.update(encoded)


def is_sha256_fingerprint(value: Any) -> bool:
    """Return whether *value* is one canonical package SHA-256 identifier."""

    return isinstance(value, str) and _SHA256_FINGERPRINT.fullmatch(value) is not None


def matrix_definition_policy(kind: str) -> str:
    """Return the versioned mathematical-definition identifier for *kind*."""

    try:
        return MATRIX_DEFINITION_POLICIES[kind]
    except KeyError as exc:
        raise ValueError(f"没有为矩阵类型 {kind!r} 注册 definition policy") from exc


class GenomicFactorFingerprinter:
    """Incrementally identify the exact factor consumed by G/D_G builders.

    Blocks are hashed in column-major order, so the result is independent of
    marker block size while requiring only one bounded block conversion.  This
    identity follows the values actually used by the numerical kernel and is
    therefore stronger than pre/post file hashes under a concurrent ABA path
    replacement.
    """

    def __init__(
        self,
        matrix_kind: str,
        ids: Sequence[str],
        scale: float,
        effective_marker_count: int,
    ) -> None:
        if matrix_kind not in {"G", "D_G"}:
            raise ValueError("genomic factor kind 必须是 G 或 D_G")
        if effective_marker_count < 0:
            raise ValueError("effective_marker_count 必须是非负整数")
        normalized_scale = float(scale)
        if not np.isfinite(normalized_scale) or normalized_scale <= 0.0:
            raise ValueError("genomic factor scale 必须是有限正数")
        self._row_count = len(ids)
        self._expected_columns = int(effective_marker_count)
        self._seen_columns = 0
        self._digest = hashlib.sha256(b"qgmatrix-genomic-factor-v1\0")
        _update_text(self._digest, matrix_kind)
        self._digest.update(self._row_count.to_bytes(8, "little"))
        self._digest.update(self._expected_columns.to_bytes(8, "little"))
        self._digest.update(np.asarray(normalized_scale, dtype="<f8").tobytes())
        for individual_id in ids:
            _update_text(self._digest, str(individual_id))

    def update(self, factor_block: np.ndarray) -> None:
        """Add one consecutive ``individual x marker`` factor block."""

        block = np.asarray(factor_block)
        if block.ndim != 2 or block.shape[0] != self._row_count:
            raise ValueError("genomic factor block 行维度与 IDs 不一致")
        if not np.isfinite(block).all():
            raise ValueError("genomic factor block 必须全部有限")
        canonical = np.asfortranarray(block, dtype="<f8")
        self._digest.update(canonical.tobytes(order="F"))
        self._seen_columns += block.shape[1]

    def finish(self) -> str:
        """Return the identity after enforcing the expected column count."""

        if self._seen_columns != self._expected_columns:
            raise RuntimeError(
                "genomic factor 实际列数与 effective_marker_count 不一致"
            )
        return f"sha256:{self._digest.hexdigest()}"


def _canonical_integrity_value(value: Any, active: set[int]) -> Any:
    """Convert metadata/diagnostics to deterministic, type-aware JSON data."""

    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if np.isnan(value):
            return {"__float__": "nan"}
        if np.isposinf(value):
            return {"__float__": "+inf"}
        if np.isneginf(value):
            return {"__float__": "-inf"}
        # ``float.hex`` preserves signed zero and every finite binary value.
        return {"__float__": value.hex()}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes_sha256__": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, os.PathLike):
        return {"__path__": os.fspath(value)}
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
        if array.dtype.hasobject:
            return {
                "__ndarray_object__": _canonical_integrity_value(
                    array.tolist(), active
                ),
                "shape": list(array.shape),
            }
        contiguous = np.ascontiguousarray(array)
        return {
            "__ndarray__": {
                "dtype": contiguous.dtype.str,
                "shape": list(contiguous.shape),
                "sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
            }
        }
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)

    identity = id(value)
    if identity in active:
        raise ValueError("metadata/diagnostics 不能包含循环引用")
    if isinstance(value, Mapping):
        active.add(identity)
        try:
            items = []
            for key, item in value.items():
                canonical_key = _canonical_integrity_value(key, active)
                canonical_value = _canonical_integrity_value(item, active)
                encoded_key = json.dumps(
                    canonical_key,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                items.append((encoded_key, canonical_key, canonical_value))
            items.sort(key=lambda item: item[0])
            return {"__mapping__": [[key, item] for _, key, item in items]}
        finally:
            active.remove(identity)
    if isinstance(value, (list, tuple)):
        active.add(identity)
        try:
            return {
                "__sequence_type__": type(value).__name__,
                "items": [_canonical_integrity_value(item, active) for item in value],
            }
        finally:
            active.remove(identity)
    if isinstance(value, (set, frozenset)):
        active.add(identity)
        try:
            items = [_canonical_integrity_value(item, active) for item in value]
            items.sort(
                key=lambda item: json.dumps(
                    item,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            return {"__set_type__": type(value).__name__, "items": items}
        finally:
            active.remove(identity)
    raise TypeError(
        "metadata/diagnostics 包含不支持的完整性字段类型: "
        f"{type(value).__module__}.{type(value).__qualname__}"
    )


def structured_fingerprint(value: Any) -> str:
    """Hash nested metadata without relying on mutable object identity."""

    canonical = _canonical_integrity_value(value, set())
    serialized = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(b"qgmatrix-structured-fingerprint-v1\0")
    digest.update(serialized)
    return f"sha256:{digest.hexdigest()}"


def artifact_fingerprint(
    matrix_identity: str,
    matrix_kind: str,
    metadata: Mapping[str, Any],
) -> str:
    """Bind a matrix identity, kind, and complete persisted metadata envelope."""

    if not is_sha256_fingerprint(matrix_identity):
        raise ValueError("matrix_identity 必须是规范 sha256 指纹")
    if not isinstance(matrix_kind, str) or not matrix_kind.strip():
        raise ValueError("matrix_kind 必须是非空字符串")
    excluded = {
        "artifact_fingerprint",
        "format",
        "format_version",
        "matrix_kind",
        "matrix_name",
    }
    semantic_metadata = {
        key: value for key, value in metadata.items() if key not in excluded
    }
    return structured_fingerprint(
        {
            "matrix_fingerprint": matrix_identity,
            "matrix_kind": matrix_kind,
            "metadata": semantic_metadata,
        }
    )


def matrix_fingerprint(
    matrix: np.ndarray,
    ids: Sequence[str],
    *,
    indices: Sequence[int] | None = None,
) -> str:
    """Hash IDs, exact numeric dtype, and values without a full-size temporary.

    Byte order is normalized to little endian so an equivalent array has the
    same identity across architectures.  The numeric dtype remains part of the
    identity: casting everything to float64 would lose integer distinctions
    above ``2**53`` and could let a modified NPZ pass its integrity check.
    """

    array = np.asarray(matrix)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("fingerprint matrix must be square")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise TypeError("fingerprint matrix must contain real numeric values")
    selected = None if indices is None else np.asarray(indices, dtype=np.intp)
    selected_size = array.shape[0] if selected is None else len(selected)
    if len(ids) != selected_size:
        raise ValueError("fingerprint IDs and selected matrix dimension differ")
    canonical_dtype = array.dtype.newbyteorder("<")
    digest = hashlib.sha256(b"qgmatrix-matrix-fingerprint-v2\0")
    digest.update(selected_size.to_bytes(8, "little"))
    _update_text(digest, canonical_dtype.str)
    for individual_id in ids:
        _update_text(digest, str(individual_id))
    for start in range(0, selected_size, _MATRIX_ROW_BLOCK_SIZE):
        stop = min(start + _MATRIX_ROW_BLOCK_SIZE, selected_size)
        if selected is None:
            block = array[start:stop]
        else:
            block = array[np.ix_(selected[start:stop], selected)]
        canonical = np.ascontiguousarray(block, dtype=canonical_dtype)
        digest.update(canonical.tobytes(order="C"))
    return f"sha256:{digest.hexdigest()}"


def pedigree_fingerprint(pedigree: pd.DataFrame) -> str:
    """Hash one normalized parent-before-offspring pedigree definition."""

    digest = hashlib.sha256(b"qgmatrix-pedigree-fingerprint-v1\0")
    rows = []
    for row in pedigree.loc[:, ["ID", "Sire", "Dam"]].itertuples(index=False):
        parents = sorted((str(row.Sire), str(row.Dam)))
        rows.append((str(row.ID), parents[0], parents[1]))
    rows.sort()
    digest.update(len(rows).to_bytes(8, "little"))
    for individual_id, parent_a, parent_b in rows:
        _update_text(digest, individual_id)
        _update_text(digest, parent_a)
        _update_text(digest, parent_b)
    return f"sha256:{digest.hexdigest()}"


def _genotype_source_paths(source: str | os.PathLike[str]) -> tuple[Path, ...]:
    """Resolve a CSV path or the three files in one PLINK binary dataset."""

    source_path = Path(os.fspath(source))
    if source_path.suffix.casefold() == ".csv":
        return (source_path,)
    source_text = os.fspath(source_path)
    suffix = source_path.suffix.casefold()
    if suffix in {".bed", ".bim", ".fam"}:
        source_text = source_text[: -len(suffix)]
    return tuple(
        Path(f"{source_text}{extension}") for extension in (".bed", ".bim", ".fam")
    )


def _genotype_source_state(paths: Sequence[Path]) -> GenotypeSourceState:
    """Capture file identity and timestamps without reading source content."""

    state = []
    for path in paths:
        status = path.stat()
        state.append(
            (
                os.fspath(path.resolve()),
                int(status.st_dev),
                int(status.st_ino),
                int(status.st_size),
                int(status.st_mtime_ns),
                int(status.st_ctime_ns),
            )
        )
    return tuple(state)


def capture_genotype_source(
    source: str | os.PathLike[str],
) -> GenotypeSourceCapture:
    """Hash one stable genotype source and retain its post-hash file state.

    The content is read once.  Call :func:`verify_genotype_source_unchanged`
    after matrix construction so a normal concurrent replacement cannot pair
    a matrix built from one dataset with the fingerprint of another.
    """

    paths = _genotype_source_paths(source)
    if not paths or any(not path.is_file() for path in paths):
        return None, None

    before = _genotype_source_state(paths)
    digest = hashlib.sha256(b"qgmatrix-genotype-source-fingerprint-v1\0")
    for path in paths:
        _update_text(digest, path.suffix.casefold())
        digest.update(path.stat().st_size.to_bytes(8, "little"))
        with path.open("rb") as handle:
            while chunk := handle.read(_FILE_CHUNK_SIZE):
                digest.update(chunk)
    after = _genotype_source_state(paths)
    if before != after:
        raise RuntimeError("基因型源文件在计算来源指纹期间发生变化；请重新运行")
    return f"sha256:{digest.hexdigest()}", after


def verify_genotype_source_unchanged(
    source: str | os.PathLike[str],
    expected_state: GenotypeSourceState | None,
    expected_fingerprint: str | None = None,
) -> None:
    """Rehash and reject a source changed after its initial capture.

    A post-build content hash is intentionally required when an initial hash
    exists.  File size and timestamps alone are not a correctness boundary:
    they can be restored after an in-place same-size replacement and can be
    stale on network filesystems.
    """

    if expected_state is None:
        if expected_fingerprint is not None:
            raise RuntimeError("基因型来源指纹存在但文件状态缺失")
        current_fingerprint, current_state = capture_genotype_source(source)
        if current_fingerprint is not None or current_state is not None:
            raise RuntimeError(
                "基因型源文件在初始检查后才变为完整可用；请重新运行以建立稳定来源"
            )
        return
    if not integrity_reverify_enabled():
        # Relaxed mode: verify file identity by stat state only.  A same-size
        # in-place replacement is no longer detected here; this trade-off is
        # taken explicitly by callers wrapping their pipeline in
        # relaxed_integrity_checks().
        try:
            current_state = _genotype_source_state(_genotype_source_paths(source))
        except OSError as exc:
            raise RuntimeError("基因型源文件在矩阵构建期间消失或不可访问") from exc
        if current_state != expected_state:
            raise RuntimeError("基因型源文件在矩阵构建期间发生变化；结果已拒绝")
        return
    try:
        current_fingerprint, current_state = capture_genotype_source(source)
    except OSError as exc:
        raise RuntimeError("基因型源文件在矩阵构建期间消失或不可访问") from exc
    if (
        current_state != expected_state
        or expected_fingerprint is None
        or current_fingerprint != expected_fingerprint
    ):
        raise RuntimeError("基因型源文件在矩阵构建期间发生变化；结果已拒绝")


def genotype_source_fingerprint(source: str | os.PathLike[str]) -> str | None:
    """Hash CSV or complete PLINK BED/BIM/FAM content when files are present."""

    fingerprint, _ = capture_genotype_source(source)
    return fingerprint


__all__ = [
    "GenomicFactorFingerprinter",
    "MATRIX_DEFINITION_POLICIES",
    "UNVERIFIED_PROVENANCE_STATUS",
    "VERIFIED_PROVENANCE_STATUS",
    "artifact_fingerprint",
    "capture_genotype_source",
    "genotype_source_fingerprint",
    "is_sha256_fingerprint",
    "matrix_fingerprint",
    "matrix_definition_policy",
    "pedigree_fingerprint",
    "structured_fingerprint",
    "verify_genotype_source_unchanged",
]
