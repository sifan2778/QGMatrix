"""Stable, labelled Python API for relationship-matrix construction.

The numerical modules retain their lightweight historical return values.  This
module adds the package-level contract needed by downstream applications: every
builder returns a validated matrix together with its IDs and matrix kind, and
the result can be saved or inverted without losing that labelling information.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike, fspath
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .genomic import (
    build_d_matrix_vitezica,
    build_e_matrix_hadamard,
    build_g_matrix_vanraden,
)
from .genomic_inverse import build_g_inverse_vanraden
from .io import load_matrix_metadata, load_matrix_with_ids, save_matrix
from .linalg import InverseResult, invert_spd
from .pedigree import (
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    load_pedigree,
    renumber_pedigree,
)
from .single_step import HMatrixBuilder, build_hd_matrix
from .validation import validate_relationship_matrix

PathInput = str | PathLike[str]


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
    diagnostics: InverseResult | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind 必须是非空字符串")
        self.kind = self.kind.strip()
        self.matrix, self.ids = validate_relationship_matrix(
            self.matrix,
            self.ids,
            matrix_name=self.kind,
        )
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata 必须是映射")
        self.metadata = dict(self.metadata)

    @property
    def shape(self) -> tuple[int, int]:
        """Return the dense matrix shape without copying it."""

        return self.matrix.shape

    def as_tuple(self) -> tuple[np.ndarray, list[str]]:
        """Return the legacy ``(matrix, ids)`` representation."""

        return self.matrix, list(self.ids)

    def save(self, filename: PathInput) -> Path:
        """Save this matrix as CSV, NPY+ID sidecar, or self-contained NPZ."""

        target = Path(filename)
        serialized_metadata: dict[str, Any] | None = None
        if target.suffix.casefold() == ".npz":
            serialized_metadata = dict(self.metadata)
            serialized_metadata["matrix_kind"] = self.kind
            if self.diagnostics is not None:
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
        save_matrix(
            self.matrix,
            self.ids,
            fspath(target),
            matrix_name=self.kind,
            metadata=serialized_metadata,
        )
        return target

    def inverse(
        self,
        lambda_reg: float = 0.0,
        *,
        fallback: str = "raise",
        symmetry_tol: float = 1e-10,
        output_path: PathInput | None = None,
    ) -> RelationshipMatrix:
        """Return a labelled full inverse and optionally save it immediately."""

        result = invert_spd(
            self.matrix,
            lambda_reg=lambda_reg,
            fallback=fallback,
            symmetry_tol=symmetry_tol,
        )
        inverse_matrix = RelationshipMatrix(
            result.inverse,
            self.ids,
            kind=f"{self.kind}_inverse",
            metadata={
                "source": {
                    "matrix_kind": self.kind,
                    "metadata": dict(self.metadata),
                },
                "operation": "inverse",
            },
            diagnostics=result,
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

    result = RelationshipMatrix(matrix, ids, kind=kind, metadata=metadata or {})
    if output_path is not None:
        result.save(output_path)
    return result


def _prepare_pedigree(pedigree: pd.DataFrame | PathInput) -> pd.DataFrame:
    """Load when needed, then complete and topologically order a pedigree."""

    if isinstance(pedigree, (str, PathLike)):
        frame = load_pedigree(pedigree)
    elif isinstance(pedigree, pd.DataFrame):
        frame = pedigree
    else:
        raise TypeError("pedigree 必须是路径或 pandas.DataFrame")
    return renumber_pedigree(frame)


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
        if expected_kind is not None and source.kind != expected_kind:
            raise ValueError(
                f"{matrix_name} 输入必须是 {expected_kind} artifact；"
                f"当前 kind={source.kind!r}"
            )
        return validate_relationship_matrix(
            source.matrix,
            source.ids,
            matrix_name=matrix_name,
        )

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


def _source_record(source: LabelledInput, *, expected_kind: str) -> dict[str, Any]:
    """Return serializable construction provenance for a composed matrix."""

    if isinstance(source, RelationshipMatrix):
        return {
            "matrix_kind": source.kind,
            "metadata": dict(source.metadata),
        }
    return {"matrix_kind": expected_kind, "metadata": {}}


def load_relationship_matrix(
    path: PathInput,
    *,
    kind: str | None = None,
) -> RelationshipMatrix:
    """Load a labelled artifact, restoring NPZ metadata when available."""

    path_string = fspath(path)
    metadata = load_matrix_metadata(path_string)
    stored_kind = metadata.get("matrix_kind") or metadata.get("matrix_name")
    if kind is not None and stored_kind is not None and kind != stored_kind:
        raise ValueError(
            f"请求的 kind={kind!r} 与 NPZ 中保存的 kind={stored_kind!r} 不一致"
        )
    inferred_kind = kind or stored_kind or "matrix"
    if not isinstance(inferred_kind, str) or not inferred_kind.strip():
        raise ValueError("NPZ metadata 中的 matrix_kind 必须是非空字符串")
    matrix, ids = load_matrix_with_ids(path_string, matrix_name=inferred_kind)
    diagnostics = _diagnostics_from_metadata(matrix, metadata)
    return RelationshipMatrix(
        matrix,
        ids,
        kind=inferred_kind,
        metadata=metadata,
        diagnostics=diagnostics,
    )


def _diagnostics_from_metadata(
    matrix: np.ndarray,
    metadata: Mapping[str, Any],
) -> InverseResult | None:
    """Reconstruct diagnostics written by :meth:`RelationshipMatrix.save`."""

    fields = {
        "inverse_method",
        "lambda_reg",
        "fallback",
        "fallback_used",
        "rank",
        "residual_frobenius",
        "residual_max",
    }
    present_fields = fields.intersection(metadata)
    inverse_specific_fields = fields - {"lambda_reg"}
    has_inverse_diagnostics = (
        bool(present_fields.intersection(inverse_specific_fields))
        or metadata.get("operation") == "inverse"
    )
    if has_inverse_diagnostics and present_fields != fields:
        missing_fields = ", ".join(sorted(fields - present_fields))
        raise ValueError(f"NPZ metadata 的逆矩阵诊断字段不完整: {missing_fields}")
    if not has_inverse_diagnostics:
        return None

    method = metadata["inverse_method"]
    fallback = metadata["fallback"]
    fallback_used = metadata["fallback_used"]
    if method not in {"cholesky", "woodbury", "pinv"}:
        raise ValueError("NPZ metadata 中的 inverse_method 无效")
    if fallback not in {"raise", "pinv"}:
        raise ValueError("NPZ metadata 中的 fallback 无效")
    if not isinstance(fallback_used, bool):
        raise ValueError("NPZ metadata 中的 fallback_used 必须是布尔值")
    try:
        lambda_reg = float(metadata["lambda_reg"])
        rank = int(metadata["rank"])
        residual_frobenius = float(metadata["residual_frobenius"])
        residual_max = float(metadata["residual_max"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("NPZ metadata 中的逆矩阵诊断值无效") from exc
    diagnostics_values = (lambda_reg, residual_frobenius, residual_max)
    if not all(np.isfinite(value) and value >= 0 for value in diagnostics_values):
        raise ValueError("NPZ metadata 中的逆矩阵诊断值必须是有限非负数")
    if not 0 <= rank <= matrix.shape[0]:
        raise ValueError("NPZ metadata 中的 rank 超出矩阵维度")
    if fallback_used != (method == "pinv"):
        raise ValueError("NPZ metadata 中的 inverse_method 与 fallback_used 不一致")
    return InverseResult(
        inverse=matrix,
        method=method,
        lambda_reg=lambda_reg,
        fallback=fallback,
        fallback_used=fallback_used,
        rank=rank,
        residual_frobenius=residual_frobenius,
        residual_max=residual_max,
    )


def build_a(
    pedigree: pd.DataFrame | PathInput,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build a pedigree additive relationship matrix ``A``."""

    matrix, ids = build_a_matrix_tabular(_prepare_pedigree(pedigree))
    return _finish(
        matrix,
        ids,
        kind="A",
        metadata={"method": "tabular"},
        output_path=output_path,
    )


def build_da(
    pedigree: pd.DataFrame | PathInput,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the pedigree dominance relationship matrix ``D_A``."""

    matrix, ids = build_d_matrix_from_pedigree(_prepare_pedigree(pedigree))
    return _finish(
        matrix,
        ids,
        kind="D_A",
        metadata={"method": "pedigree_dominance"},
        output_path=output_path,
    )


def build_g(
    bfile_prefix: PathInput,
    bending_val: float = 0.01,
    block_size: int = 2048,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build a VanRaden additive genomic relationship matrix ``G``."""

    matrix, ids = build_g_matrix_vanraden(
        fspath(bfile_prefix),
        bending_val=bending_val,
        block_size=block_size,
    )
    return _finish(
        matrix,
        ids,
        kind="G",
        metadata={
            "method": "VanRaden1",
            "bending_val": float(bending_val),
            "block_size": int(block_size),
        },
        output_path=output_path,
    )


def build_g_inverse(
    bfile_prefix: PathInput,
    bending_val: float = 0.01,
    block_size: int = 2048,
    *,
    inverse_method: str = "auto",
    lambda_reg: float = 0.0,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build an exact dense ``G`` inverse directly from PLINK genotypes.

    Unlike :meth:`RelationshipMatrix.inverse`, this source-aware entry point can
    use the centered genotype factor for Woodbury.  Auto-v1 selects Woodbury
    only for a positive total ridge and ``2*q < n``, where ``q`` is the number
    of non-zero centered marker columns; equality stays on Cholesky.
    """

    result = build_g_inverse_vanraden(
        fspath(bfile_prefix),
        bending_val=bending_val,
        block_size=block_size,
        inverse_method=inverse_method,
        lambda_reg=lambda_reg,
    )
    source_metadata = {
        "method": "VanRaden1",
        "bending_val": result.bending_val,
        "block_size": int(block_size),
        "individual_count": result.individual_count,
        "marker_count": result.marker_count,
        "observed_marker_count": result.observed_marker_count,
        "effective_marker_count": result.effective_marker_count,
        "scale": result.scale,
    }
    artifact = RelationshipMatrix(
        result.inverse,
        result.ids,
        kind="G_inverse",
        metadata={
            "operation": "inverse",
            "source": {"matrix_kind": "G", "metadata": source_metadata},
            "requested_inverse_method": result.selection.requested_method,
            "selected_inverse_method": result.selection.selected_method,
            "auto_policy": result.selection.policy,
            "selection_reason": result.selection.reason,
            "total_ridge": result.total_ridge,
            "dense_output_bytes": result.individual_count**2 * 8,
        },
        diagnostics=result.diagnostics,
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

    matrix, ids = build_d_matrix_vitezica(
        fspath(genotype_source),
        block_size=block_size,
        bending_val=bending_val,
    )
    return _finish(
        matrix,
        ids,
        kind="D_G",
        metadata={
            "method": "Vitezica",
            "bending_val": float(bending_val),
            "block_size": int(block_size),
        },
        output_path=output_path,
    )


def build_e(
    genomic: LabelledInput,
    ids: Sequence[Any] | None = None,
    *,
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the additive-by-additive epistatic matrix ``E = G # G``."""

    source = _source_record(genomic, expected_kind="G")
    genomic_matrix, genomic_ids = _matrix_parts(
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
        metadata={"method": "Hadamard", "sources": {"G": source}},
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
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the single-step additive relationship matrix ``H``."""

    sources = {
        "A": _source_record(additive, expected_kind="A"),
        "G": _source_record(genomic, expected_kind="G"),
    }
    additive_matrix, additive_ids = _matrix_parts(
        additive,
        additive_ids,
        matrix_name="A",
        expected_kind="A",
    )
    genomic_matrix, genomic_ids = _matrix_parts(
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
            "tau": float(tau),
            "omega": float(omega),
            "use_float32": bool(use_float32),
            "lambda_reg": float(lambda_reg),
            "sources": sources,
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
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Build the single-step dominance relationship matrix ``H_D``."""

    sources = {
        "D_A": _source_record(pedigree_dominance, expected_kind="D_A"),
        "D_G": _source_record(genomic_dominance, expected_kind="D_G"),
    }
    pedigree_matrix, pedigree_ids = _matrix_parts(
        pedigree_dominance,
        pedigree_ids,
        matrix_name="D_A",
        expected_kind="D_A",
    )
    genomic_matrix, genomic_ids = _matrix_parts(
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
            "tau": float(tau),
            "omega": float(omega),
            "use_float32": bool(use_float32),
            "lambda_reg": float(lambda_reg),
            "sources": sources,
        },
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
    output_path: PathInput | None = None,
) -> RelationshipMatrix:
    """Invert any labelled relationship matrix without discarding its IDs."""

    if isinstance(source, RelationshipMatrix):
        if ids is not None:
            raise ValueError("传入 RelationshipMatrix 时不能重复指定 IDs")
        return source.inverse(
            lambda_reg=lambda_reg,
            fallback=fallback,
            symmetry_tol=symmetry_tol,
            output_path=output_path,
        )

    matrix, normalized_ids = _matrix_parts(source, ids, matrix_name=kind)
    return RelationshipMatrix(matrix, normalized_ids, kind=kind).inverse(
        lambda_reg=lambda_reg,
        fallback=fallback,
        symmetry_tol=symmetry_tol,
        output_path=output_path,
    )


__all__ = [
    "RelationshipMatrix",
    "build_a",
    "build_da",
    "build_dg",
    "build_e",
    "build_g",
    "build_g_inverse",
    "build_h",
    "build_hd",
    "invert_matrix",
    "load_relationship_matrix",
]
