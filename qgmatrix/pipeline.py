"""High-level orchestration for the legacy all-matrix workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._logging import log
from .genomic import (
    build_d_matrix_vitezica,
    build_e_matrix_hadamard,
    build_g_matrix_vanraden,
    shared_marker_statistics,
)
from .io import _save_verified_matrix as save_matrix
from .pedigree import (
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    load_pedigree,
    renumber_pedigree,
)
from .provenance import (
    VERIFIED_PROVENANCE_STATUS,
    GenotypeSourceCapture,
    capture_genotype_source,
    matrix_definition_policy,
    matrix_fingerprint,
    pedigree_fingerprint,
)
from .single_step import HMatrixBuilder, build_hd_matrix

_PLINK_COMPONENT_SUFFIXES = (".bed", ".bim", ".fam")


@dataclass
class _PipelineState:
    """Track dense intermediates only until their final downstream consumer."""

    pedigree: Any | None = None
    pedigree_source_fingerprint: str | None = None
    additive: Any | None = None
    additive_ids: Any | None = None
    additive_metadata: Any | None = None
    pedigree_dominance: Any | None = None
    pedigree_dominance_ids: Any | None = None
    pedigree_dominance_metadata: Any | None = None
    genomic: Any | None = None
    genomic_ids: Any | None = None
    genomic_metadata: Any | None = None
    genomic_dominance: Any | None = None
    genomic_dominance_ids: Any | None = None
    genomic_dominance_metadata: Any | None = None
    # Shared per-marker statistics let the G and D_G stages decode the PLINK
    # source once for frequencies instead of once per builder.
    marker_statistics: Any | None = None


def _save_built_matrix(
    matrix,
    ids,
    filename: str,
    matrix_kind: str,
    metadata: dict[str, Any],
) -> None:
    """Save one pipeline result with full metadata for canonical NPZ output."""

    save_options = {"matrix_name": matrix_kind}
    if os.path.splitext(filename)[1].casefold() == ".npz":
        serialized_metadata = dict(metadata)
        serialized_metadata["provenance_status"] = VERIFIED_PROVENANCE_STATUS
        serialized_metadata["matrix_fingerprint"] = matrix_fingerprint(matrix, ids)
        save_options["metadata"] = serialized_metadata
    save_matrix(matrix, ids, filename, **save_options)


def _source_record(
    matrix_kind: str,
    metadata: dict[str, Any],
    matrix,
    ids,
) -> dict[str, Any]:
    """Build the common provenance record used by composed matrices."""

    return {
        "matrix_kind": matrix_kind,
        "metadata": dict(metadata),
        "provenance_verified": True,
        "ids": list(ids),
        "matrix_fingerprint": matrix_fingerprint(matrix, ids),
    }


def _require_finite_real(
    value: Any,
    name: str,
    *,
    nonnegative: bool = False,
) -> float:
    """Normalize a numerical pipeline option before any artifact is emitted."""

    if (
        isinstance(value, (bool, np.bool_, str, bytes))
        or not np.isscalar(value)
        or not np.isrealobj(value)
    ):
        qualifier = "有限非负实数" if nonnegative else "有限实数"
        raise TypeError(f"{name} 必须是{qualifier}")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        qualifier = "有限非负实数" if nonnegative else "有限实数"
        raise TypeError(f"{name} 必须是{qualifier}") from exc
    if not np.isfinite(normalized):
        qualifier = "有限非负实数" if nonnegative else "有限实数"
        raise ValueError(f"{name} 必须是{qualifier}")
    if nonnegative and normalized < 0.0:
        raise ValueError(f"{name} 必须是有限非负实数")
    return normalized


def _require_boolean(value: Any, name: str) -> bool:
    """Accept only actual booleans for switches that alter matrix semantics."""

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} 必须是布尔值")
    return bool(value)


def _validate_pipeline_options(
    *,
    tau: Any,
    omega: Any,
    bending: Any,
    dg_bending: Any,
    lambda_reg: Any,
    use_float32: Any,
    build_de: Any,
) -> tuple[float, float, float, float, float, bool, bool]:
    """Validate every numerical/boolean option as one all-or-nothing gate."""

    return (
        _require_finite_real(tau, "tau"),
        _require_finite_real(omega, "omega"),
        _require_finite_real(bending, "bending", nonnegative=True),
        _require_finite_real(dg_bending, "dg_bending", nonnegative=True),
        _require_finite_real(lambda_reg, "lambda_reg", nonnegative=True),
        _require_boolean(use_float32, "use_float32"),
        _require_boolean(build_de, "build_de"),
    )


def _validate_pipeline_inputs(
    pedigree_file: str | None,
    bfile_prefix: str | None,
    build_de: bool,
) -> None:
    """Reject unusable inputs before the pipeline can emit partial artifacts."""

    missing_paths: list[str] = []
    if pedigree_file and not os.path.exists(pedigree_file):
        missing_paths.append(pedigree_file)

    direct_csv = bool(bfile_prefix and bfile_prefix.casefold().endswith(".csv"))
    if bfile_prefix:
        if direct_csv:
            if not os.path.exists(bfile_prefix):
                missing_paths.append(bfile_prefix)
        else:
            missing_paths.extend(
                bfile_prefix + suffix
                for suffix in _PLINK_COMPONENT_SUFFIXES
                if not os.path.exists(bfile_prefix + suffix)
            )

    if missing_paths:
        raise FileNotFoundError(
            "输入文件不存在或 PLINK 文件集不完整，缺少: " + ", ".join(missing_paths)
        )
    if direct_csv and not build_de:
        raise ValueError("CSV 基因型输入仅支持构建 D_G；请设置 build_de=True。")


def _run_additive_pedigree_stage(
    state: _PipelineState,
    pedigree_file: str | None,
    out_prefix: str,
    output_format: str,
) -> None:
    if pedigree_file and os.path.exists(pedigree_file):
        log("=== 开始构建 A 矩阵 ===")
        state.pedigree = renumber_pedigree(load_pedigree(pedigree_file))
        state.additive, state.additive_ids = build_a_matrix_tabular(state.pedigree)
        source_fingerprint = pedigree_fingerprint(state.pedigree)
        state.pedigree_source_fingerprint = source_fingerprint
        state.additive_metadata = {
            "method": "tabular",
            "definition_policy": matrix_definition_policy("A"),
            "source_data_fingerprint": source_fingerprint,
        }
        _save_built_matrix(
            state.additive,
            state.additive_ids,
            f"{out_prefix}_A.{output_format}",
            "A",
            state.additive_metadata,
        )
    elif pedigree_file:
        raise FileNotFoundError(f"系谱文件不存在: {pedigree_file}")


def _run_additive_genomic_stage(
    state: _PipelineState,
    bfile_prefix: str | None,
    out_prefix: str,
    bending: float,
    output_format: str,
    source_capture: GenotypeSourceCapture | None,
) -> None:
    if not bfile_prefix:
        return

    has_plink = os.path.exists(bfile_prefix + ".bed")
    has_direct = os.path.exists(bfile_prefix)
    if has_plink:
        assert source_capture is not None
        log("=== 开始构建 G 矩阵 ===")
        genomic_provenance: dict[str, str] = {}
        state.genomic, state.genomic_ids = build_g_matrix_vanraden(
            bfile_prefix,
            bending_val=bending,
            _source_provenance=genomic_provenance,
            _source_capture=source_capture,
            _precomputed_statistics=state.marker_statistics,
        )
        state.genomic_metadata = {
            "method": "VanRaden1",
            "definition_policy": matrix_definition_policy("G"),
            "bending_val": float(bending),
            "block_size": 2048,
        }
        state.genomic_metadata.update(genomic_provenance)
        _save_built_matrix(
            state.genomic,
            state.genomic_ids,
            f"{out_prefix}_G.{output_format}",
            "G",
            state.genomic_metadata,
        )
    elif not has_direct:
        raise FileNotFoundError(f"PLINK 文件不存在: {bfile_prefix}.bed")


def _run_epistatic_stage(
    state: _PipelineState,
    out_prefix: str,
    build_de: bool,
    output_format: str,
) -> None:
    if build_de and state.genomic is not None:
        log("=== 开始构建 E 矩阵 (Epistatic) ===")
        epistatic = build_e_matrix_hadamard(state.genomic)
        _save_built_matrix(
            epistatic,
            state.genomic_ids,
            f"{out_prefix}_E.{output_format}",
            "E",
            {
                "method": "Hadamard",
                "definition_policy": matrix_definition_policy("E"),
                "sources": {
                    "G": _source_record(
                        "G",
                        state.genomic_metadata,
                        state.genomic,
                        state.genomic_ids,
                    ),
                },
            },
        )
        del epistatic


def _run_pedigree_dominance_stage(
    state: _PipelineState,
    pedigree_file: str | None,
    out_prefix: str,
    output_format: str,
) -> None:
    if not pedigree_file:
        return
    if state.pedigree is None:
        raise RuntimeError("系谱阶段未保留构建 D_A 所需的编号系谱")

    log("=== 开始构建 D_A 矩阵 (基于系谱的显性矩阵) ===")
    (
        state.pedigree_dominance,
        state.pedigree_dominance_ids,
    ) = build_d_matrix_from_pedigree(state.pedigree)
    state.pedigree_dominance_metadata = {
        "method": "pedigree_dominance",
        "definition_policy": matrix_definition_policy("D_A"),
        "source_data_fingerprint": state.pedigree_source_fingerprint,
    }
    _save_built_matrix(
        state.pedigree_dominance,
        state.pedigree_dominance_ids,
        f"{out_prefix}_DA.{output_format}",
        "D_A",
        state.pedigree_dominance_metadata,
    )
    state.pedigree = None
    state.pedigree_source_fingerprint = None


def _run_genomic_dominance_stage(
    state: _PipelineState,
    bfile_prefix: str | None,
    out_prefix: str,
    dg_bending: float,
    build_de: bool,
    output_format: str,
    source_capture: GenotypeSourceCapture | None,
) -> None:
    if not build_de or not bfile_prefix:
        return

    has_plink = os.path.exists(bfile_prefix + ".bed")
    has_direct = os.path.exists(bfile_prefix)
    if not (has_plink or has_direct):
        raise FileNotFoundError(f"PLINK 文件不存在: {bfile_prefix}.bed")
    assert source_capture is not None

    log("=== 开始构建 D_G 矩阵 (基于基因组的显性矩阵) ===")
    dominance_provenance: dict[str, str] = {}
    (
        state.genomic_dominance,
        state.genomic_dominance_ids,
    ) = build_d_matrix_vitezica(
        bfile_prefix,
        bending_val=dg_bending,
        _source_provenance=dominance_provenance,
        _source_capture=source_capture,
        _precomputed_statistics=state.marker_statistics,
    )
    state.genomic_dominance_metadata = {
        "method": "Vitezica",
        "definition_policy": matrix_definition_policy("D_G"),
        "bending_val": float(dg_bending),
        "block_size": 2048,
    }
    state.genomic_dominance_metadata.update(dominance_provenance)
    _save_built_matrix(
        state.genomic_dominance,
        state.genomic_dominance_ids,
        f"{out_prefix}_DG.{output_format}",
        "D_G",
        state.genomic_dominance_metadata,
    )


def _run_additive_single_step_stage(
    state: _PipelineState,
    pedigree_file: str | None,
    bfile_prefix: str | None,
    out_prefix: str,
    tau: float,
    omega: float,
    use_float32: bool,
    lambda_reg: float,
    output_format: str,
) -> None:
    try:
        if state.additive is not None and state.genomic is not None:
            log("=== 开始构建 H 矩阵 ===")
            builder = HMatrixBuilder(
                state.additive,
                state.additive_ids,
                state.genomic,
                state.genomic_ids,
            )
            single_step, single_step_ids = builder.compute(
                tau=tau,
                omega=omega,
                use_float32=use_float32,
                lambda_reg=lambda_reg,
            )
            _save_built_matrix(
                single_step,
                single_step_ids,
                f"{out_prefix}_H.{output_format}",
                "H",
                {
                    "method": "Martini",
                    "definition_policy": matrix_definition_policy("H"),
                    "tau": float(tau),
                    "omega": float(omega),
                    "use_float32": bool(use_float32),
                    "lambda_reg": float(lambda_reg),
                    "sources": {
                        "A": _source_record(
                            "A",
                            state.additive_metadata,
                            state.additive,
                            state.additive_ids,
                        ),
                        "G": _source_record(
                            "G",
                            state.genomic_metadata,
                            state.genomic,
                            state.genomic_ids,
                        ),
                    },
                },
            )
            del single_step, single_step_ids, builder
        elif pedigree_file and bfile_prefix:
            log("跳过 H 矩阵构建 (需要同时成功生成 A 和 G)。")
    finally:
        # E/H are the last consumers of additive dense sources.  Clear all
        # references before allocating D_A and D_G so the two matrix families
        # cannot overlap at the pipeline peak.
        state.additive = None
        state.additive_ids = None
        state.additive_metadata = None
        state.genomic = None
        state.genomic_ids = None
        state.genomic_metadata = None


def _run_dominance_single_step_stage(
    state: _PipelineState,
    pedigree_file: str | None,
    bfile_prefix: str | None,
    out_prefix: str,
    tau: float,
    omega: float,
    use_float32: bool,
    build_de: bool,
    lambda_reg: float,
    output_format: str,
) -> None:
    try:
        if (
            build_de
            and state.pedigree_dominance is not None
            and state.genomic_dominance is not None
        ):
            log("=== 开始构建 H_D 矩阵 (单步法显性矩阵) ===")
            single_step_dominance, single_step_dominance_ids = build_hd_matrix(
                state.pedigree_dominance,
                state.pedigree_dominance_ids,
                state.genomic_dominance,
                state.genomic_dominance_ids,
                tau=tau,
                omega=omega,
                use_float32=use_float32,
                lambda_reg=lambda_reg,
            )
            _save_built_matrix(
                single_step_dominance,
                single_step_dominance_ids,
                f"{out_prefix}_HD.{output_format}",
                "H_D",
                {
                    "method": "Martini",
                    "definition_policy": matrix_definition_policy("H_D"),
                    "tau": float(tau),
                    "omega": float(omega),
                    "use_float32": bool(use_float32),
                    "lambda_reg": float(lambda_reg),
                    "sources": {
                        "D_A": _source_record(
                            "D_A",
                            state.pedigree_dominance_metadata,
                            state.pedigree_dominance,
                            state.pedigree_dominance_ids,
                        ),
                        "D_G": _source_record(
                            "D_G",
                            state.genomic_dominance_metadata,
                            state.genomic_dominance,
                            state.genomic_dominance_ids,
                        ),
                    },
                },
            )
            del single_step_dominance, single_step_dominance_ids
        elif build_de and pedigree_file and bfile_prefix:
            log("跳过 H_D 矩阵构建 (需要同时成功生成 D_A 和 D_G)。")
    finally:
        state.pedigree_dominance = None
        state.pedigree_dominance_ids = None
        state.pedigree_dominance_metadata = None
        state.genomic_dominance = None
        state.genomic_dominance_ids = None
        state.genomic_dominance_metadata = None


def run_matrix_pipeline(
    pedigree_file: str | None = None,
    bfile_prefix: str | None = None,
    out_prefix: str = "output",
    tau: float = 1.0,
    omega: float = 1.0,
    bending: float = 0.01,
    use_float32: bool = False,
    build_de: bool = True,
    lambda_reg: float = 0.0,
    output_format: str = "csv",
    dg_bending: float = 0.0,
) -> None:
    """Build every available matrix while bounding dense-source lifetimes.

    The allocation order is ``A + G -> E/H -> D_A + D_G -> H_D``.  Thus the
    additive and dominance matrix families never coexist as dense pipeline
    intermediates, while each matrix is still written as soon as it is built.

    The default zero ridge follows the canonical H/H_D block formula. A positive
    ``lambda_reg`` explicitly opts into the historical two-block compatibility
    regularization.
    """

    if not pedigree_file and not bfile_prefix:
        raise ValueError("必须至少指定 pedigree_file 或 bfile_prefix。")

    if not isinstance(output_format, str):
        raise TypeError("output_format 必须是 csv、npy 或 npz")
    output_format = output_format.casefold().removeprefix(".")
    if output_format not in {"csv", "npy", "npz"}:
        raise ValueError("output_format 必须是 csv、npy 或 npz")

    (
        tau,
        omega,
        bending,
        dg_bending,
        lambda_reg,
        use_float32,
        build_de,
    ) = _validate_pipeline_options(
        tau=tau,
        omega=omega,
        bending=bending,
        dg_bending=dg_bending,
        lambda_reg=lambda_reg,
        use_float32=use_float32,
        build_de=build_de,
    )
    _validate_pipeline_inputs(pedigree_file, bfile_prefix, build_de)
    source_capture = capture_genotype_source(bfile_prefix) if bfile_prefix else None

    output_directory = os.path.dirname(out_prefix)
    if output_directory and not os.path.exists(output_directory):
        log(f"创建输出目录: {output_directory}")
        os.makedirs(output_directory, exist_ok=True)

    state = _PipelineState()
    if bfile_prefix and build_de and os.path.exists(bfile_prefix + ".bed"):
        # Decode the PLINK source once for marker statistics so the G and D_G
        # stages share one frequency pass instead of one decode each.
        state.marker_statistics = shared_marker_statistics(bfile_prefix)
    try:
        _run_additive_pedigree_stage(
            state,
            pedigree_file,
            out_prefix,
            output_format,
        )
        _run_additive_genomic_stage(
            state,
            bfile_prefix,
            out_prefix,
            bending,
            output_format,
            source_capture,
        )
        _run_epistatic_stage(state, out_prefix, build_de, output_format)
        _run_additive_single_step_stage(
            state,
            pedigree_file,
            bfile_prefix,
            out_prefix,
            tau,
            omega,
            use_float32,
            lambda_reg,
            output_format,
        )
        _run_pedigree_dominance_stage(
            state,
            pedigree_file,
            out_prefix,
            output_format,
        )
        _run_genomic_dominance_stage(
            state,
            bfile_prefix,
            out_prefix,
            dg_bending,
            build_de,
            output_format,
            source_capture,
        )
        _run_dominance_single_step_stage(
            state,
            pedigree_file,
            bfile_prefix,
            out_prefix,
            tau,
            omega,
            use_float32,
            build_de,
            lambda_reg,
            output_format,
        )
    finally:
        # Also release partial results if a downstream constructor or writer
        # fails; callers may catch and retry within the same long-lived process.
        for field_name in vars(state):
            setattr(state, field_name, None)


__all__ = ["run_matrix_pipeline"]
