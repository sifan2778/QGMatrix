"""Stable, labelled Python API for relationship-matrix construction.

The numerical modules retain their lightweight historical return values.  This
module adds the package-level contract needed by downstream applications: every
builder returns a validated matrix together with its IDs and matrix kind, and
the result can be saved or inverted without losing that labelling information.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from os import PathLike, fspath
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .additive_inverse import build_a_inverse_from_pedigree
from .artifact_diagnostics import (
    ArtifactDiagnostics,
    _diagnostics_from_metadata,
    _is_finite_nonnegative_metadata_value,
)
from .dominance_inverse import build_dg_inverse_vitezica
from .genomic import (
    build_d_matrix_vitezica,
    build_e_matrix_hadamard,
    build_g_matrix_vanraden,
)
from .genomic_inverse import build_g_inverse_vanraden
from .io import (
    _load_prevalidated_matrix_bundle,
    _resolve_format,
    _save_prevalidated_matrix,
)
from .linalg import (
    DEFAULT_MAX_INVERSE_RESIDUAL,
    InverseResult,
    _validated_max_inverse_residual,
    invert_spd,
    require_inverse_quality,
)
from .pedigree import (
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    load_pedigree,
    renumber_pedigree,
)
from .pedigree_inverse import build_da_inverse_from_pedigree
from .provenance import (
    UNVERIFIED_PROVENANCE_STATUS,
    VERIFIED_PROVENANCE_STATUS,
    integrity_reverify_enabled,
    is_sha256_fingerprint,
    matrix_definition_policy,
    matrix_fingerprint,
    pedigree_fingerprint,
    relaxed_integrity_checks,
    structured_fingerprint,
)
from .single_step import HMatrixBuilder, build_hd_matrix
from .single_step_inverse import build_single_step_inverse
from .validation import normalize_ids, validate_relationship_matrix

PathInput = str | PathLike[str]


@contextmanager
def _integrity_scope(reverify_integrity: bool) -> Iterator[None]:
    """Apply the caller's per-reuse integrity re-verification policy."""

    if reverify_integrity:
        yield
        return
    with relaxed_integrity_checks():
        yield


def _validate_reverify_integrity(value: Any) -> bool:
    """Accept only explicit booleans for the integrity re-check policy."""

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("reverify_integrity 必须是布尔值")
    return bool(value)


def _validate_optional_output_path(output_path: PathInput | None) -> None:
    """Reject unsupported output formats before any expensive construction."""

    if output_path is not None:
        _resolve_format(fspath(output_path))


def _diagnostics_integrity_payload(
    diagnostics: ArtifactDiagnostics | None,
    matrix_identity: str,
) -> Mapping[str, Any] | None:
    """Return scalar diagnostics plus any embedded inverse-array identity."""

    if diagnostics is None:
        return None
    type_name = f"{type(diagnostics).__module__}.{type(diagnostics).__qualname__}"
    if isinstance(diagnostics, InverseResult):
        return {
            "type": type_name,
            "inverse_matrix_fingerprint": matrix_identity,
            "method": diagnostics.method,
            "lambda_reg": diagnostics.lambda_reg,
            "fallback": diagnostics.fallback,
            "fallback_used": diagnostics.fallback_used,
            "rank": diagnostics.rank,
            "residual_frobenius": diagnostics.residual_frobenius,
            "residual_max": diagnostics.residual_max,
        }
    return {"type": type_name, "values": asdict(diagnostics)}


@dataclass(slots=True)
class RelationshipMatrix:
    """A validated dense relationship matrix with stable row/column labels.

    Instances are returned by the high-level ``build_*`` functions below.  The
    numeric array remains directly available through :attr:`matrix`, while
    :meth:`save` and :meth:`inverse` preserve the ID ordering required by
    downstream analyses.
    """

    matrix: np.ndarray
    ids: Sequence[Any]
    kind: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: ArtifactDiagnostics | None = field(default=None, repr=False)
    _provenance_verified: bool = field(default=False, repr=False, kw_only=True)
    _integrity_fingerprint: str = field(init=False, repr=False)
    _integrity_kind: str = field(init=False, repr=False)
    _integrity_provenance_verified: bool = field(init=False, repr=False)
    _metadata_integrity_fingerprint: str = field(init=False, repr=False)
    _diagnostics_integrity_fingerprint: str = field(init=False, repr=False)
    _prevalidated_fingerprint: str | None = field(
        default=None,
        repr=False,
        kw_only=True,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind 必须是非空字符串")
        self.kind = self.kind.strip()
        if self._prevalidated_fingerprint is None:
            self.matrix, self.ids = validate_relationship_matrix(
                self.matrix,
                self.ids,
                matrix_name=self.kind,
            )
            current_fingerprint = matrix_fingerprint(self.matrix, self.ids)
        else:
            if not is_sha256_fingerprint(self._prevalidated_fingerprint):
                raise ValueError("_prevalidated_fingerprint 必须是规范 sha256 指纹")
            # A private loader path already validated all numeric values,
            # symmetry, labels, and this identity.  Avoid two more dense scans.
            self.matrix = np.asarray(self.matrix)
            self.ids = list(self.ids)
            current_fingerprint = self._prevalidated_fingerprint
            self._prevalidated_fingerprint = None
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata 必须是映射")
        # Detach nested caller-owned objects.  The public mapping remains
        # inspectable, but any later mutation is detected before save/reuse.
        self.metadata = deepcopy(dict(self.metadata))
        if (
            isinstance(self.diagnostics, InverseResult)
            and self.diagnostics.inverse is not self.matrix
        ):
            diagnostics_fingerprint = matrix_fingerprint(
                self.diagnostics.inverse,
                self.ids,
            )
            if diagnostics_fingerprint != current_fingerprint:
                raise ValueError(
                    f"{self.kind} matrix 与 diagnostics.inverse 内容不一致"
                )
            self.diagnostics = replace(self.diagnostics, inverse=self.matrix)
        stored_fingerprint = self.metadata.get("matrix_fingerprint")
        if stored_fingerprint is not None and stored_fingerprint != current_fingerprint:
            raise ValueError(
                f"{self.kind} 的矩阵内容与 metadata.matrix_fingerprint 不一致"
            )
        self.metadata["matrix_fingerprint"] = current_fingerprint
        self._integrity_fingerprint = current_fingerprint
        self._integrity_kind = self.kind
        self._integrity_provenance_verified = self._provenance_verified
        self._metadata_integrity_fingerprint = structured_fingerprint(self.metadata)
        self._diagnostics_integrity_fingerprint = structured_fingerprint(
            _diagnostics_integrity_payload(
                self.diagnostics,
                current_fingerprint,
            )
        )

    def _assert_matrix_integrity(self) -> str:
        """Reject mutation of a labelled artifact after it was constructed."""

        if not integrity_reverify_enabled():
            # Relaxed mode (explicit opt-in via relaxed_integrity_checks or
            # reverify_integrity=False): skip the O(n^2) content re-hash and
            # trust the constructor seal, while still rejecting every mutation
            # observable through the cheap structural fields.
            if (
                self.kind != self._integrity_kind
                or self._provenance_verified != self._integrity_provenance_verified
                or self.metadata.get("matrix_fingerprint")
                != self._integrity_fingerprint
                or structured_fingerprint(self.metadata)
                != self._metadata_integrity_fingerprint
                or structured_fingerprint(
                    _diagnostics_integrity_payload(
                        self.diagnostics,
                        self._integrity_fingerprint,
                    )
                )
                != self._diagnostics_integrity_fingerprint
            ):
                raise ValueError(
                    f"{self.kind} artifact matrix, IDs, kind, metadata, or "
                    "diagnostics changed after loading/building"
                )
            return self._integrity_fingerprint

        current_fingerprint = matrix_fingerprint(self.matrix, self.ids)
        current_metadata_fingerprint = structured_fingerprint(self.metadata)
        current_diagnostics_fingerprint = structured_fingerprint(
            _diagnostics_integrity_payload(
                self.diagnostics,
                current_fingerprint,
            )
        )
        if (
            current_fingerprint != self._integrity_fingerprint
            or self.kind != self._integrity_kind
            or self._provenance_verified != self._integrity_provenance_verified
            or self.metadata.get("matrix_fingerprint") != self._integrity_fingerprint
            or current_metadata_fingerprint != self._metadata_integrity_fingerprint
            or current_diagnostics_fingerprint
            != self._diagnostics_integrity_fingerprint
        ):
            raise ValueError(
                f"{self.kind} artifact matrix, IDs, kind, metadata, or diagnostics "
                "changed after loading/building"
            )
        return current_fingerprint

    @property
    def shape(self) -> tuple[int, int]:
        """Return the dense matrix shape without copying it."""

        return self.matrix.shape

    def as_tuple(self) -> tuple[np.ndarray, list[str]]:
        """Return the legacy ``(matrix, ids)`` representation."""

        return self.matrix, list(self.ids)

    def save(self, filename: PathInput) -> Path:
        """Save this matrix as CSV, NPY+ID sidecar, or self-contained NPZ."""

        _validate_optional_output_path(filename)
        current_fingerprint = self._assert_matrix_integrity()
        target = Path(filename)
        serialized_metadata: dict[str, Any] | None = None
        if target.suffix.casefold() == ".npz":
            serialized_metadata = dict(self.metadata)
            serialized_metadata["matrix_kind"] = self.kind
            serialized_metadata["provenance_status"] = (
                VERIFIED_PROVENANCE_STATUS
                if self._provenance_verified
                else UNVERIFIED_PROVENANCE_STATUS
            )
            if isinstance(self.diagnostics, InverseResult):
                serialized_metadata.update(
                    {
                        "inverse_method": self.diagnostics.method,
                        "lambda_reg": self.diagnostics.lambda_reg,
                        "fallback": self.diagnostics.fallback,
                        "fallback_used": self.diagnostics.fallback_used,
                        "rank": self.diagnostics.rank,
                        "residual_frobenius": (self.diagnostics.residual_frobenius),
                        "residual_max": self.diagnostics.residual_max,
                    }
                )
        _save_prevalidated_matrix(
            self.matrix,
            self.ids,
            fspath(target),
            matrix_name=self.kind,
            metadata=serialized_metadata,
            provenance_status=(
                VERIFIED_PROVENANCE_STATUS
                if self._provenance_verified
                else UNVERIFIED_PROVENANCE_STATUS
            ),
            matrix_identity=current_fingerprint,
        )
        return target

    def inverse(
        self,
        lambda_reg: float = 0.0,
        *,
        fallback: str = "raise",
        symmetry_tol: float = 1e-10,
        max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
        output_path: PathInput | None = None,
    ) -> RelationshipMatrix:
        """Return a labelled full inverse and optionally save it immediately."""

        _validate_optional_output_path(output_path)
        residual_tolerance = _validated_max_inverse_residual(max_residual)
        source_fingerprint = self._assert_matrix_integrity()
        result = invert_spd(
            self.matrix,
            lambda_reg=lambda_reg,
            fallback=fallback,
            symmetry_tol=symmetry_tol,
        )
        if result.method != "pinv":
            residual_tolerance = require_inverse_quality(
                result,
                self.matrix.shape[0],
                residual_tolerance,
                matrix_name=self.kind,
            )
        inverse_matrix = RelationshipMatrix(
            result.inverse,
            self.ids,
            kind=f"{self.kind}_inverse",
            metadata={
                "source": {
                    "matrix_kind": self.kind,
                    "metadata": {
                        key: value
                        for key, value in self.metadata.items()
                        if key != "matrix_fingerprint"
                    },
                    "ids": list(self.ids),
                    "matrix_fingerprint": source_fingerprint,
                },
                "operation": "inverse",
                "max_residual": residual_tolerance,
            },
            diagnostics=result,
            _provenance_verified=True,
        )
        if output_path is not None:
            inverse_matrix.save(output_path)
        return inverse_matrix


LabelledInput = RelationshipMatrix | tuple[np.ndarray, Sequence[Any]] | np.ndarray


def _finish(
    matrix: np.ndarray,
    ids: Sequence[Any],
    *,
    kind: str,
    metadata: Mapping[str, Any] | None = None,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Validate, label, and optionally persist one builder result."""

    result = RelationshipMatrix(
        matrix,
        ids,
        kind=kind,
        metadata=metadata or {},
        _provenance_verified=True,
    )
    if output_path is not None:
        result.save(output_path)
    return result


def _pedigree_frame(pedigree: pd.DataFrame | PathInput) -> pd.DataFrame:
    """Load one pedigree input without changing its row or parent set."""

    if isinstance(pedigree, (str, PathLike)):
        frame = load_pedigree(pedigree)
    elif isinstance(pedigree, pd.DataFrame):
        frame = pedigree
    else:
        raise TypeError("pedigree 必须是路径或 pandas.DataFrame")
    return frame


def _prepare_pedigree(pedigree: pd.DataFrame | PathInput) -> pd.DataFrame:
    """Load when needed, then complete and topologically order a pedigree."""

    return renumber_pedigree(_pedigree_frame(pedigree))


def _with_source_data_fingerprint(
    metadata: Mapping[str, Any],
    fingerprint: str | None,
    *,
    kind: str | None = None,
    factor_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Attach a deterministic source identity when the source is inspectable."""

    result = dict(metadata)
    if kind is not None:
        result["definition_policy"] = matrix_definition_policy(kind)
    if fingerprint is not None:
        result["source_data_fingerprint"] = fingerprint
    if factor_fingerprint is not None:
        result["source_factor_fingerprint"] = factor_fingerprint
    return result


def _matrix_parts(
    source: LabelledInput,
    ids: Sequence[Any] | None,
    *,
    matrix_name: str,
    expected_kind: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Normalize an artifact, legacy tuple, or explicitly labelled array."""

    if isinstance(source, RelationshipMatrix):
        if ids is not None:
            raise ValueError("传入 RelationshipMatrix 时不能重复指定 IDs")
        source._assert_matrix_integrity()
        if expected_kind is not None and source.kind != expected_kind:
            raise ValueError(
                f"{matrix_name} 输入必须是 {expected_kind} artifact；"
                f"当前 kind={source.kind!r}"
            )
        # The constructor validated the matrix and the integrity seal just
        # proved it is unchanged.  Re-running finite/symmetry scans here would
        # only add another O(n^2) pass over a dense artifact.
        return source.matrix, list(source.ids)

    if isinstance(source, tuple):
        if len(source) != 2:
            raise ValueError("矩阵元组必须是 (matrix, ids)")
        if ids is not None:
            raise ValueError("传入 (matrix, ids) 元组时不能重复指定 IDs")
        source, ids = source

    if ids is None:
        raise ValueError(
            f"裸 {matrix_name} 数组必须同时提供 IDs，或改传 RelationshipMatrix"
        )
    return validate_relationship_matrix(source, ids, matrix_name=matrix_name)


def _matrix_parts_with_source(
    source: LabelledInput,
    ids: Sequence[Any] | None,
    *,
    matrix_name: str,
    expected_kind: str,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Validate one component once and return its provenance in the same pass."""

    if isinstance(source, RelationshipMatrix):
        if ids is not None:
            raise ValueError("传入 RelationshipMatrix 时不能重复指定 IDs")
        source_fingerprint = source._assert_matrix_integrity()
        if source.kind != expected_kind:
            raise ValueError(
                f"{matrix_name} 输入必须是 {expected_kind} artifact；"
                f"当前 kind={source.kind!r}"
            )
        source_record = {
            "matrix_kind": source.kind,
            "metadata": {
                key: value
                for key, value in source.metadata.items()
                if key != "matrix_fingerprint"
            },
            "provenance_verified": source._provenance_verified,
            "ids": list(source.ids),
            "matrix_fingerprint": source_fingerprint,
        }
        return source.matrix, list(source.ids), source_record

    matrix, normalized_ids = _matrix_parts(
        source,
        ids,
        matrix_name=matrix_name,
        expected_kind=expected_kind,
    )
    source_record = {
        "matrix_kind": expected_kind,
        "metadata": {},
        "provenance_verified": False,
        "ids": list(normalized_ids),
        "matrix_fingerprint": matrix_fingerprint(matrix, normalized_ids),
    }
    return matrix, normalized_ids, source_record


def load_relationship_matrix(
    path: PathInput,
    *,
    kind: str | None = None,
) -> RelationshipMatrix:
    """Load a labelled artifact, restoring NPZ metadata when available."""

    path_string = fspath(path)
    matrix, ids, metadata, current_matrix_fingerprint = (
        _load_prevalidated_matrix_bundle(
            path_string,
            matrix_name=kind or "matrix",
        )
    )
    stored_kind = metadata.get("matrix_kind") or metadata.get("matrix_name")
    if kind is not None and stored_kind is not None and kind != stored_kind:
        raise ValueError(
            f"请求的 kind={kind!r} 与 NPZ 中保存的 kind={stored_kind!r} 不一致"
        )
    inferred_kind = kind or stored_kind or "matrix"
    if not isinstance(inferred_kind, str) or not inferred_kind.strip():
        raise ValueError("NPZ metadata 中的 matrix_kind 必须是非空字符串")
    recorded_artifact_fingerprint = metadata.get("artifact_fingerprint")
    verified_artifact_envelope = recorded_artifact_fingerprint is not None
    diagnostics = _diagnostics_from_metadata(matrix, ids, metadata)
    is_inverse_artifact = (
        inferred_kind.endswith("_inverse")
        or metadata.get("operation") == "inverse"
        or diagnostics is not None
    )
    return RelationshipMatrix(
        matrix,
        ids,
        kind=inferred_kind,
        metadata=metadata,
        diagnostics=diagnostics,
        _prevalidated_fingerprint=current_matrix_fingerprint,
        _provenance_verified=bool(
            verified_artifact_envelope
            and metadata.get("provenance_status") == VERIFIED_PROVENANCE_STATUS
            and is_inverse_artifact
            and diagnostics is not None
        )
        if is_inverse_artifact
        else bool(
            verified_artifact_envelope
            and metadata.get("provenance_status") == VERIFIED_PROVENANCE_STATUS
        ),
    )


def build_a(
    pedigree: pd.DataFrame | PathInput,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build a pedigree additive relationship matrix ``A``."""

    _validate_optional_output_path(output_path)
    ordered = _prepare_pedigree(pedigree)
    matrix, ids = build_a_matrix_tabular(ordered)
    return _finish(
        matrix,
        ids,
        kind="A",
        metadata=_with_source_data_fingerprint(
            {"method": "tabular"},
            pedigree_fingerprint(ordered),
            kind="A",
        ),
        output_path=output_path,
    )


def build_a_inverse(
    pedigree: pd.DataFrame | PathInput,
    *,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Construct exact dense ``A^-1`` directly with Henderson's pedigree rule."""

    _validate_optional_output_path(output_path)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    pedigree_frame = _pedigree_frame(pedigree)
    source_fingerprint = pedigree_fingerprint(_prepare_pedigree(pedigree_frame))
    result = build_a_inverse_from_pedigree(
        pedigree_frame,
        max_residual=residual_tolerance,
    )
    artifact = RelationshipMatrix(
        result.inverse,
        result.ids,
        kind="A_inverse",
        metadata={
            "operation": "inverse",
            "method": result.diagnostics.method,
            "inverse_diagnostics_scope": "direct",
            "diagnostic_type": "pedigree_additive",
            "direct_diagnostics": asdict(result.diagnostics),
            "construction": asdict(result.metadata),
            "max_residual": result.max_residual,
            "source": {
                "matrix_kind": "A",
                "ids": list(result.ids),
                "metadata": _with_source_data_fingerprint(
                    {"method": "tabular"},
                    source_fingerprint,
                    kind="A",
                ),
            },
            "dense_output_bytes": result.inverse.size * result.inverse.itemsize,
        },
        diagnostics=result.diagnostics,
        _provenance_verified=True,
    )
    if output_path is not None:
        artifact.save(output_path)
    return artifact


def build_da(
    pedigree: pd.DataFrame | PathInput,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the pedigree dominance relationship matrix ``D_A``."""

    _validate_optional_output_path(output_path)
    ordered = _prepare_pedigree(pedigree)
    matrix, ids = build_d_matrix_from_pedigree(ordered)
    return _finish(
        matrix,
        ids,
        kind="D_A",
        metadata=_with_source_data_fingerprint(
            {"method": "pedigree_dominance"},
            pedigree_fingerprint(ordered),
            kind="D_A",
        ),
        output_path=output_path,
    )


def build_da_inverse(
    pedigree: pd.DataFrame | PathInput,
    *,
    inverse_method: str = "auto",
    lambda_reg: float = 0.0,
    fallback: str = "raise",
    symmetry_tol: float = 1e-10,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build a complete dense inverse of the package's current ``D_A``.

    ``auto`` uses exact full-sib-class compression when ``2*k < n`` and dense
    Cholesky otherwise.  This accelerates repeated full-sib families without
    changing the current non-inbred, diagonal-one dominance definition.
    """

    _validate_optional_output_path(output_path)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    ordered = _prepare_pedigree(pedigree)
    source_fingerprint = pedigree_fingerprint(ordered)
    result = build_da_inverse_from_pedigree(
        ordered,
        inverse_method=inverse_method,
        lambda_reg=lambda_reg,
        fallback=fallback,
        symmetry_tol=symmetry_tol,
        max_residual=residual_tolerance,
    )
    artifact = RelationshipMatrix(
        result.inverse,
        result.ids,
        kind="D_A_inverse",
        metadata={
            "operation": "inverse",
            "source": {
                "matrix_kind": "D_A",
                "ids": list(result.ids),
                "metadata": _with_source_data_fingerprint(
                    {"method": "pedigree_dominance"},
                    source_fingerprint,
                    kind="D_A",
                ),
            },
            "requested_inverse_method": result.selection.requested_method,
            "selected_inverse_method": result.selection.selected_method,
            "auto_policy": result.selection.policy,
            "selection_reason": result.selection.reason,
            "individual_count": result.individual_count,
            "full_sib_class_count": result.full_sib_class_count,
            "isolated_count": result.isolated_count,
            "full_parent_individual_count": (
                result.partition.full_parent_individual_count
            ),
            "largest_full_sib_class_size": max(
                (len(indices) for indices in result.partition.member_indices),
                default=0,
            ),
            "dense_output_bytes": result.inverse.size * result.inverse.itemsize,
            "max_residual": result.max_residual,
        },
        diagnostics=result.diagnostics,
        _provenance_verified=True,
    )
    if output_path is not None:
        artifact.save(output_path)
    return artifact


def build_g(
    bfile_prefix: PathInput,
    bending_val: float = 0.01,
    block_size: int = 2048,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build a VanRaden additive genomic relationship matrix ``G``."""

    _validate_optional_output_path(output_path)
    source_provenance: dict[str, str] = {}
    matrix, ids = build_g_matrix_vanraden(
        fspath(bfile_prefix),
        bending_val=bending_val,
        block_size=block_size,
        _source_provenance=source_provenance,
    )
    source_metadata = _with_source_data_fingerprint(
        {
            "method": "VanRaden1",
            "bending_val": float(bending_val),
            "block_size": int(block_size),
        },
        source_provenance.get("source_data_fingerprint"),
        kind="G",
        factor_fingerprint=source_provenance.get("source_factor_fingerprint"),
    )
    return _finish(
        matrix,
        ids,
        kind="G",
        metadata=source_metadata,
        output_path=output_path,
    )


def build_g_inverse(
    bfile_prefix: PathInput,
    bending_val: float = 0.01,
    block_size: int = 2048,
    *,
    inverse_method: str = "auto",
    lambda_reg: float = 0.0,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build an exact dense ``G`` inverse directly from PLINK genotypes.

    Unlike :meth:`RelationshipMatrix.inverse`, this source-aware entry point can
    use the centered genotype factor for Woodbury.  Auto-v1 selects Woodbury
    only for a positive total ridge and ``2*q < n``, where ``q`` is the number
    of non-zero centered marker columns; equality stays on Cholesky.
    """

    _validate_optional_output_path(output_path)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    result = build_g_inverse_vanraden(
        fspath(bfile_prefix),
        bending_val=bending_val,
        block_size=block_size,
        inverse_method=inverse_method,
        lambda_reg=lambda_reg,
        max_residual=residual_tolerance,
    )
    source_metadata = _with_source_data_fingerprint(
        {
            "method": "VanRaden1",
            "bending_val": result.bending_val,
            "block_size": int(block_size),
            "individual_count": result.individual_count,
            "marker_count": result.marker_count,
            "observed_marker_count": result.observed_marker_count,
            "effective_marker_count": result.effective_marker_count,
            "scale": result.scale,
        },
        result.source_data_fingerprint,
        kind="G",
        factor_fingerprint=result.source_factor_fingerprint,
    )
    artifact = RelationshipMatrix(
        result.inverse,
        result.ids,
        kind="G_inverse",
        metadata={
            "operation": "inverse",
            "source": {
                "matrix_kind": "G",
                "ids": list(result.ids),
                "metadata": source_metadata,
            },
            "requested_inverse_method": result.selection.requested_method,
            "selected_inverse_method": result.selection.selected_method,
            "auto_policy": result.selection.policy,
            "selection_reason": result.selection.reason,
            "total_ridge": result.total_ridge,
            "max_residual": result.max_residual,
            "dense_output_bytes": result.individual_count**2 * 8,
        },
        diagnostics=result.diagnostics,
        _provenance_verified=True,
    )
    if output_path is not None:
        artifact.save(output_path)
    return artifact


def build_dg(
    genotype_source: PathInput,
    block_size: int = 2048,
    bending_val: float = 0.0,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build a Vitezica genomic dominance relationship matrix ``D_G``."""

    _validate_optional_output_path(output_path)
    source_provenance: dict[str, str] = {}
    matrix, ids = build_d_matrix_vitezica(
        fspath(genotype_source),
        block_size=block_size,
        bending_val=bending_val,
        _source_provenance=source_provenance,
    )
    source_metadata = _with_source_data_fingerprint(
        {
            "method": "Vitezica",
            "bending_val": float(bending_val),
            "block_size": int(block_size),
        },
        source_provenance.get("source_data_fingerprint"),
        kind="D_G",
        factor_fingerprint=source_provenance.get("source_factor_fingerprint"),
    )
    return _finish(
        matrix,
        ids,
        kind="D_G",
        metadata=source_metadata,
        output_path=output_path,
    )


def build_dg_inverse(
    genotype_source: PathInput,
    block_size: int = 2048,
    bending_val: float = 0.0,
    *,
    inverse_method: str = "auto",
    lambda_reg: float = 0.0,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build an exact dense Vitezica ``D_G`` inverse from its genotype source.

    The source-aware path retains the Vitezica factor needed by Woodbury.
    ``auto`` uses Woodbury only for a positive total ridge and ``2*q < n``;
    raw zero-ridge ``D_G`` instead goes through strict Cholesky because it can
    be positive definite when its dominance factor has full row rank.
    """

    _validate_optional_output_path(output_path)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    result = build_dg_inverse_vitezica(
        fspath(genotype_source),
        block_size=block_size,
        bending_val=bending_val,
        inverse_method=inverse_method,
        lambda_reg=lambda_reg,
        max_residual=residual_tolerance,
    )
    source_metadata = _with_source_data_fingerprint(
        {
            "method": "Vitezica",
            "source_format": result.source_format,
            "bending_val": result.bending_val,
            "block_size": int(block_size),
            "individual_count": result.individual_count,
            "marker_count": result.marker_count,
            "observed_marker_count": result.observed_marker_count,
            "effective_marker_count": result.effective_marker_count,
            "scale": result.scale,
        },
        result.source_data_fingerprint,
        kind="D_G",
        factor_fingerprint=result.source_factor_fingerprint,
    )
    artifact = RelationshipMatrix(
        result.inverse,
        result.ids,
        kind="D_G_inverse",
        metadata={
            "operation": "inverse",
            "source": {
                "matrix_kind": "D_G",
                "ids": list(result.ids),
                "metadata": source_metadata,
            },
            "requested_inverse_method": result.selection.requested_method,
            "selected_inverse_method": result.selection.selected_method,
            "auto_policy": result.selection.policy,
            "selection_reason": result.selection.reason,
            "total_ridge": result.total_ridge,
            "max_residual": result.max_residual,
            "dense_output_bytes": result.individual_count**2 * 8,
        },
        diagnostics=result.diagnostics,
        _provenance_verified=True,
    )
    if output_path is not None:
        artifact.save(output_path)
    return artifact


def build_e(
    genomic: LabelledInput,
    ids: Sequence[Any] | None = None,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the additive-by-additive epistatic matrix ``E = G # G``."""

    _validate_optional_output_path(output_path)
    genomic_matrix, genomic_ids, source = _matrix_parts_with_source(
        genomic,
        ids,
        matrix_name="G",
        expected_kind="G",
    )
    epistatic = build_e_matrix_hadamard(genomic_matrix)
    return _finish(
        epistatic,
        genomic_ids,
        kind="E",
        metadata={
            "method": "Hadamard",
            "definition_policy": matrix_definition_policy("E"),
            "sources": {"G": source},
        },
        output_path=output_path,
    )


def build_h(
    additive: LabelledInput,
    genomic: LabelledInput,
    *,
    additive_ids: Sequence[Any] | None = None,
    genomic_ids: Sequence[Any] | None = None,
    tau: float = 1.0,
    omega: float = 1.0,
    use_float32: bool = False,
    lambda_reg: float = 0.0,
    reverify_integrity: bool = True,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the single-step additive relationship matrix ``H``.

    ``reverify_integrity=False`` skips the per-reuse dense re-hash of source
    artifacts built in the same call; the default re-verifies everything.
    """

    _validate_optional_output_path(output_path)
    if not isinstance(use_float32, (bool, np.bool_)):
        raise TypeError("use_float32 必须是布尔值")
    use_float32 = bool(use_float32)
    with _integrity_scope(_validate_reverify_integrity(reverify_integrity)):
        additive_matrix, additive_ids, additive_source = _matrix_parts_with_source(
            additive,
            additive_ids,
            matrix_name="A",
            expected_kind="A",
        )
        genomic_matrix, genomic_ids, genomic_source = _matrix_parts_with_source(
            genomic,
            genomic_ids,
            matrix_name="G",
            expected_kind="G",
        )
        matrix, result_ids = HMatrixBuilder(
            additive_matrix,
            additive_ids,
            genomic_matrix,
            genomic_ids,
        ).compute(
            tau=tau,
            omega=omega,
            use_float32=use_float32,
            lambda_reg=lambda_reg,
        )
        return _finish(
            matrix,
            result_ids,
            kind="H",
            metadata={
                "method": "Martini",
                "definition_policy": matrix_definition_policy("H"),
                "tau": float(tau),
                "omega": float(omega),
                "use_float32": bool(use_float32),
                "lambda_reg": float(lambda_reg),
                "sources": {"A": additive_source, "G": genomic_source},
            },
            output_path=output_path,
        )


def build_hd(
    pedigree_dominance: LabelledInput,
    genomic_dominance: LabelledInput,
    *,
    pedigree_ids: Sequence[Any] | None = None,
    genomic_ids: Sequence[Any] | None = None,
    tau: float = 1.0,
    omega: float = 1.0,
    use_float32: bool = False,
    lambda_reg: float = 0.0,
    reverify_integrity: bool = True,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the single-step dominance relationship matrix ``H_D``.

    ``reverify_integrity=False`` skips the per-reuse dense re-hash of source
    artifacts built in the same call; the default re-verifies everything.
    """

    _validate_optional_output_path(output_path)
    if not isinstance(use_float32, (bool, np.bool_)):
        raise TypeError("use_float32 必须是布尔值")
    use_float32 = bool(use_float32)
    with _integrity_scope(_validate_reverify_integrity(reverify_integrity)):
        pedigree_matrix, pedigree_ids, pedigree_source = _matrix_parts_with_source(
            pedigree_dominance,
            pedigree_ids,
            matrix_name="D_A",
            expected_kind="D_A",
        )
        genomic_matrix, genomic_ids, genomic_source = _matrix_parts_with_source(
            genomic_dominance,
            genomic_ids,
            matrix_name="D_G",
            expected_kind="D_G",
        )
        matrix, result_ids = build_hd_matrix(
            pedigree_matrix,
            pedigree_ids,
            genomic_matrix,
            genomic_ids,
            tau=tau,
            omega=omega,
            use_float32=use_float32,
            lambda_reg=lambda_reg,
        )
        return _finish(
            matrix,
            result_ids,
            kind="H_D",
            metadata={
                "method": "Martini",
                "definition_policy": matrix_definition_policy("H_D"),
                "tau": float(tau),
                "omega": float(omega),
                "use_float32": bool(use_float32),
                "lambda_reg": float(lambda_reg),
                "sources": {"D_A": pedigree_source, "D_G": genomic_source},
            },
            output_path=output_path,
        )


_SOURCE_IDENTITY_METHODS = {
    "A": "tabular",
    "D_A": "pedigree_dominance",
    "G": "VanRaden1",
    "D_G": "Vitezica",
}


def _normalized_source_construction_identity(
    source_kind: str,
    metadata: Any,
) -> Mapping[str, Any] | None:
    """Return the complete semantic source identity or ``None`` if legacy."""

    expected_method = _SOURCE_IDENTITY_METHODS.get(source_kind)
    if expected_method is None or not isinstance(metadata, Mapping):
        return None
    expected_policy = matrix_definition_policy(source_kind)
    if (
        metadata.get("method") != expected_method
        or metadata.get("definition_policy") != expected_policy
    ):
        return None
    identity: dict[str, Any] = {
        "matrix_kind": source_kind,
        "method": expected_method,
        "definition_policy": expected_policy,
    }
    if source_kind in {"G", "D_G"}:
        factor_fingerprint = metadata.get("source_factor_fingerprint")
        if not is_sha256_fingerprint(factor_fingerprint):
            return None
        bending = metadata.get("bending_val")
        if not _is_finite_nonnegative_metadata_value(bending):
            return None
        identity["source_factor_fingerprint"] = factor_fingerprint
        identity["bending_val"] = float(bending)
    else:
        source_fingerprint = metadata.get("source_data_fingerprint")
        if not is_sha256_fingerprint(source_fingerprint):
            return None
        identity["source_data_fingerprint"] = source_fingerprint
    return identity


def _check_inverse_artifact_kind(
    value: Any,
    expected_kind: str,
    *,
    source_kind: str | None = None,
    source_record: Mapping[str, Any] | None = None,
    source_matrix: np.ndarray | None = None,
    source_ids: Sequence[str] | None = None,
    source_indices: Sequence[int] | None = None,
    trust_unverified: bool = False,
) -> None:
    """Reject an inverse product not demonstrably tied to its current source."""

    if value is None:
        return
    if not isinstance(value, RelationshipMatrix):
        if trust_unverified:
            return
        raise ValueError(
            f"{expected_kind} 缺少可核验的来源指纹；请传入本包生成的 "
            "RelationshipMatrix/NPZ，或显式设置 trust_provided_inverses=True"
        )
    if value.kind != expected_kind:
        raise ValueError(
            f"逆矩阵输入必须是 {expected_kind} artifact；当前 kind={value.kind!r}"
        )
    value._assert_matrix_integrity()
    artifact_provenance_verified = value._provenance_verified
    if source_kind is None or source_record is None:
        return
    inverse_source = value.metadata.get("source")
    if not isinstance(inverse_source, Mapping):
        if trust_unverified:
            return
        raise ValueError(
            f"{expected_kind} 没有来源记录，无法确认它属于当前 {source_kind}；"
            "如确认无误，请显式设置 trust_provided_inverses=True"
        )
    recorded_kind = inverse_source.get("matrix_kind")
    if recorded_kind is not None and recorded_kind != source_kind:
        raise ValueError(
            f"{expected_kind} 的来源必须是 {source_kind}；记录的是 {recorded_kind!r}"
        )
    inverse_source_metadata = inverse_source.get("metadata")
    current_source_metadata = source_record.get("metadata")
    identity_verified = False
    if isinstance(inverse_source_metadata, Mapping) and isinstance(
        current_source_metadata, Mapping
    ):
        for key in (
            "method",
            "definition_policy",
            "bending_val",
            "source_data_fingerprint",
            "source_factor_fingerprint",
        ):
            if key not in inverse_source_metadata or key not in current_source_metadata:
                continue
            if inverse_source_metadata[key] != current_source_metadata[key]:
                raise ValueError(
                    f"{expected_kind} 与当前 {source_kind} 的 {key} 不一致："
                    f"{inverse_source_metadata[key]!r} != "
                    f"{current_source_metadata[key]!r}"
                )
        recorded_construction = _normalized_source_construction_identity(
            source_kind,
            inverse_source_metadata,
        )
        current_construction = (
            _normalized_source_construction_identity(
                source_kind,
                current_source_metadata,
            )
            if source_record.get("provenance_verified") is True
            else None
        )
        if recorded_construction is not None and current_construction is not None:
            if recorded_construction != current_construction:
                raise ValueError(
                    f"{expected_kind} 的完整构建来源与当前 {source_kind} 不一致"
                )
            identity_verified = recorded_kind == source_kind

    recorded_matrix_fingerprint = inverse_source.get("matrix_fingerprint")
    current_matrix_fingerprint = source_record.get("matrix_fingerprint")
    if is_sha256_fingerprint(recorded_matrix_fingerprint) and is_sha256_fingerprint(
        current_matrix_fingerprint
    ):
        if recorded_matrix_fingerprint == current_matrix_fingerprint:
            identity_verified = True
        else:
            # A matching construction recipe is not enough when both artifacts
            # carry concrete (and unequal) matrix identities.  From this point
            # onward the current matrix must independently prove equality after
            # ID realignment; malformed/missing recorded IDs must never inherit
            # the earlier construction-level success.
            identity_verified = False
            recorded_ids_value = inverse_source.get("ids")
            try:
                recorded_ids = normalize_ids(
                    recorded_ids_value,
                    matrix_name=f"{expected_kind} source",
                )
            except (TypeError, ValueError):
                recorded_ids = []
            normalized_source_ids = list(source_ids or ())
            can_realign = (
                source_matrix is not None
                and len(recorded_ids) == len(normalized_source_ids)
                and set(recorded_ids) == set(normalized_source_ids)
            )
            if can_realign:
                if source_indices is None:
                    positions = {
                        individual_id: position
                        for position, individual_id in enumerate(normalized_source_ids)
                    }
                else:
                    positions = dict(
                        zip(normalized_source_ids, source_indices, strict=True)
                    )
                reordered_indices = [
                    positions[individual_id] for individual_id in recorded_ids
                ]
                identity_verified = (
                    matrix_fingerprint(
                        source_matrix,
                        recorded_ids,
                        indices=reordered_indices,
                    )
                    == recorded_matrix_fingerprint
                )
            if not identity_verified:
                raise ValueError(
                    f"{expected_kind} 的矩阵来源指纹与当前 {source_kind} 不一致"
                )

    if (
        not identity_verified or not artifact_provenance_verified
    ) and not trust_unverified:
        raise ValueError(
            f"{expected_kind} 不是本包已核验且与当前来源匹配的逆产物；"
            "请重新生成该逆矩阵，"
            "或在确认来源后显式设置 trust_provided_inverses=True"
        )


def _direct_single_step_artifact(
    *,
    base: LabelledInput,
    genomic: LabelledInput,
    base_ids: Sequence[Any] | None,
    genomic_ids: Sequence[Any] | None,
    base_kind: str,
    genomic_kind: str,
    result_kind: str,
    tau: float,
    omega: float,
    symmetry_tol: float,
    max_residual: float,
    base_inverse: Any | None,
    base_inverse_ids: Sequence[Any] | None,
    genomic_inverse: Any | None,
    genomic_inverse_ids: Sequence[Any] | None,
    base_subset_inverse: Any | None,
    base_subset_inverse_ids: Sequence[Any] | None,
    trust_provided_inverses: bool,
    output_path: PathInput | None,
) -> RelationshipMatrix:
    """Shared labelled wrapper for canonical direct H/H_D inverse assembly."""

    _validate_optional_output_path(output_path)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    if (
        isinstance(tau, (bool, np.bool_))
        or not np.isscalar(tau)
        or not np.isrealobj(tau)
    ):
        raise TypeError("tau 必须是有限实数")
    if (
        isinstance(omega, (bool, np.bool_))
        or not np.isscalar(omega)
        or not np.isrealobj(omega)
    ):
        raise TypeError("omega 必须是有限实数")
    try:
        normalized_tau = float(tau)
        normalized_omega = float(omega)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("tau 和 omega 必须是有限实数") from exc
    if not np.isfinite(normalized_tau) or not np.isfinite(normalized_omega):
        raise ValueError("tau 和 omega 必须是有限实数")

    base_matrix, normalized_base_ids, base_source = _matrix_parts_with_source(
        base,
        base_ids,
        matrix_name=base_kind,
        expected_kind=base_kind,
    )
    genomic_matrix, normalized_genomic_ids, genomic_source = _matrix_parts_with_source(
        genomic,
        genomic_ids,
        matrix_name=genomic_kind,
        expected_kind=genomic_kind,
    )
    base_positions = {
        individual_id: position
        for position, individual_id in enumerate(normalized_base_ids)
    }
    missing_genotyped = [
        individual_id
        for individual_id in normalized_genomic_ids
        if individual_id not in base_positions
    ]
    if missing_genotyped:
        raise ValueError(
            f"{genomic_kind} 中有 ID 不在 {base_kind} 中: {missing_genotyped[:5]}"
        )
    genomic_id_set = set(normalized_genomic_ids)
    common_ids = [
        individual_id
        for individual_id in normalized_base_ids
        if individual_id in genomic_id_set
    ]
    base_indices = [base_positions[individual_id] for individual_id in common_ids]
    subset_source = {
        "matrix_kind": f"{base_kind}22",
        "metadata": {},
        "ids": list(common_ids),
        "matrix_fingerprint": matrix_fingerprint(
            base_matrix,
            common_ids,
            indices=base_indices,
        ),
    }
    _check_inverse_artifact_kind(
        base_inverse,
        f"{base_kind}_inverse",
        source_kind=base_kind,
        source_record=base_source,
        source_matrix=base_matrix,
        source_ids=normalized_base_ids,
        trust_unverified=trust_provided_inverses,
    )
    if normalized_tau != 0.0:
        _check_inverse_artifact_kind(
            genomic_inverse,
            f"{genomic_kind}_inverse",
            source_kind=genomic_kind,
            source_record=genomic_source,
            source_matrix=genomic_matrix,
            source_ids=normalized_genomic_ids,
            trust_unverified=trust_provided_inverses,
        )
    subset_inverse_required = not (normalized_omega == 0.0 and normalized_tau >= 0.0)
    if subset_inverse_required:
        _check_inverse_artifact_kind(
            base_subset_inverse,
            f"{base_kind}22_inverse",
            source_kind=f"{base_kind}22",
            source_record=subset_source,
            source_matrix=base_matrix,
            source_ids=common_ids,
            source_indices=base_indices,
            trust_unverified=trust_provided_inverses,
        )
    result = build_single_step_inverse(
        base_matrix,
        normalized_base_ids,
        genomic_matrix,
        normalized_genomic_ids,
        tau=normalized_tau,
        omega=normalized_omega,
        fallback="raise",
        symmetry_tol=symmetry_tol,
        max_residual=residual_tolerance,
        base_inverse=base_inverse,
        base_inverse_ids=base_inverse_ids,
        genomic_inverse=genomic_inverse,
        genomic_inverse_ids=genomic_inverse_ids,
        base_subset_inverse=base_subset_inverse,
        base_subset_inverse_ids=base_subset_inverse_ids,
        kind=result_kind,
    )
    artifact = RelationshipMatrix(
        result.inverse,
        result.ids,
        kind=result.kind,
        metadata={
            "operation": "inverse",
            "method": "canonical_single_step_block_inverse",
            "inverse_diagnostics_scope": "components",
            "diagnostic_type": "single_step",
            "formula": ("K_base^-1 + embed(tau*K_genomic^-1 - omega*K_base22^-1)"),
            "tau": result.tau,
            "omega": result.omega,
            "max_residual": result.max_residual,
            "genotyped_ids": result.genotyped_ids,
            "trust_provided_inverses": trust_provided_inverses,
            "component_diagnostics": asdict(result.diagnostics),
            "sources": {
                base_kind: base_source,
                genomic_kind: genomic_source,
            },
            "dense_output_bytes": result.inverse.size * result.inverse.itemsize,
        },
        diagnostics=result.diagnostics,
        _provenance_verified=True,
    )
    if output_path is not None:
        artifact.save(output_path)
    return artifact


def build_h_inverse(
    additive: LabelledInput,
    genomic: LabelledInput,
    *,
    additive_ids: Sequence[Any] | None = None,
    genomic_ids: Sequence[Any] | None = None,
    tau: float = 1.0,
    omega: float = 1.0,
    symmetry_tol: float = 1e-10,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    additive_inverse: Any | None = None,
    additive_inverse_ids: Sequence[Any] | None = None,
    genomic_inverse: Any | None = None,
    genomic_inverse_ids: Sequence[Any] | None = None,
    additive_subset_inverse: Any | None = None,
    additive_subset_inverse_ids: Sequence[Any] | None = None,
    trust_provided_inverses: bool = False,
    reverify_integrity: bool = True,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build canonical ``H^-1`` directly, without constructing and inverting H.

    Precomputed A/G/A22 inverse products are optional and are aligned by ID.
    Their source fingerprints are verified by default; legacy or raw products
    require the explicit ``trust_provided_inverses=True`` opt-in.
    There is deliberately no ``lambda_reg`` option: the direct identity is for
    the exact supplied component matrices, whereas the historical ridged H
    construction changes multiple target blocks.
    ``reverify_integrity=False`` skips per-reuse dense re-hash passes.
    """

    if not isinstance(trust_provided_inverses, (bool, np.bool_)):
        raise TypeError("trust_provided_inverses 必须是布尔值")
    with _integrity_scope(_validate_reverify_integrity(reverify_integrity)):
        return _direct_single_step_artifact(
            base=additive,
            genomic=genomic,
            base_ids=additive_ids,
            genomic_ids=genomic_ids,
            base_kind="A",
            genomic_kind="G",
            result_kind="H_inverse",
            tau=tau,
            omega=omega,
            symmetry_tol=symmetry_tol,
            max_residual=max_residual,
            base_inverse=additive_inverse,
            base_inverse_ids=additive_inverse_ids,
            genomic_inverse=genomic_inverse,
            genomic_inverse_ids=genomic_inverse_ids,
            base_subset_inverse=additive_subset_inverse,
            base_subset_inverse_ids=additive_subset_inverse_ids,
            trust_provided_inverses=bool(trust_provided_inverses),
            output_path=output_path,
        )


def build_hd_inverse(
    pedigree_dominance: LabelledInput,
    genomic_dominance: LabelledInput,
    *,
    pedigree_ids: Sequence[Any] | None = None,
    genomic_ids: Sequence[Any] | None = None,
    tau: float = 1.0,
    omega: float = 1.0,
    symmetry_tol: float = 1e-10,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    pedigree_inverse: Any | None = None,
    pedigree_inverse_ids: Sequence[Any] | None = None,
    genomic_inverse: Any | None = None,
    genomic_inverse_ids: Sequence[Any] | None = None,
    pedigree_subset_inverse: Any | None = None,
    pedigree_subset_inverse_ids: Sequence[Any] | None = None,
    trust_provided_inverses: bool = False,
    reverify_integrity: bool = True,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build canonical ``H_D^-1`` directly from D_A and D_G components."""

    if not isinstance(trust_provided_inverses, (bool, np.bool_)):
        raise TypeError("trust_provided_inverses 必须是布尔值")
    with _integrity_scope(_validate_reverify_integrity(reverify_integrity)):
        return _direct_single_step_artifact(
            base=pedigree_dominance,
            genomic=genomic_dominance,
            base_ids=pedigree_ids,
            genomic_ids=genomic_ids,
            base_kind="D_A",
            genomic_kind="D_G",
            result_kind="H_D_inverse",
            tau=tau,
            omega=omega,
            symmetry_tol=symmetry_tol,
            max_residual=max_residual,
            base_inverse=pedigree_inverse,
            base_inverse_ids=pedigree_inverse_ids,
            genomic_inverse=genomic_inverse,
            genomic_inverse_ids=genomic_inverse_ids,
            base_subset_inverse=pedigree_subset_inverse,
            base_subset_inverse_ids=pedigree_subset_inverse_ids,
            trust_provided_inverses=bool(trust_provided_inverses),
            output_path=output_path,
        )


def invert_matrix(
    source: LabelledInput,
    ids: Sequence[Any] | None = None,
    *,
    kind: str = "matrix",
    lambda_reg: float = 0.0,
    fallback: str = "raise",
    symmetry_tol: float = 1e-10,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    reverify_integrity: bool = True,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Invert any labelled relationship matrix without discarding its IDs."""

    _validate_optional_output_path(output_path)
    residual_tolerance = _validated_max_inverse_residual(max_residual)
    with _integrity_scope(_validate_reverify_integrity(reverify_integrity)):
        if isinstance(source, RelationshipMatrix):
            if ids is not None:
                raise ValueError("传入 RelationshipMatrix 时不能重复指定 IDs")
            return source.inverse(
                lambda_reg=lambda_reg,
                fallback=fallback,
                symmetry_tol=symmetry_tol,
                max_residual=residual_tolerance,
                output_path=output_path,
            )

        matrix, normalized_ids = _matrix_parts(source, ids, matrix_name=kind)
        return RelationshipMatrix(matrix, normalized_ids, kind=kind).inverse(
            lambda_reg=lambda_reg,
            fallback=fallback,
            symmetry_tol=symmetry_tol,
            max_residual=residual_tolerance,
            output_path=output_path,
        )


__all__ = [
    "RelationshipMatrix",
    "build_a",
    "build_a_inverse",
    "build_da",
    "build_da_inverse",
    "build_dg",
    "build_dg_inverse",
    "build_e",
    "build_g",
    "build_g_inverse",
    "build_h",
    "build_h_inverse",
    "build_hd",
    "build_hd_inverse",
    "invert_matrix",
    "load_relationship_matrix",
]
