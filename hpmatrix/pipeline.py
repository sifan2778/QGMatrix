"""High-level orchestration for the legacy all-matrix workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from ._logging import log
from .genomic import (
    build_d_matrix_vitezica,
    build_e_matrix_hadamard,
    build_g_matrix_vanraden,
)
from .io import save_matrix
from .pedigree import (
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    load_pedigree,
    renumber_pedigree,
)
from .single_step import HMatrixBuilder, build_hd_matrix

_PLINK_COMPONENT_SUFFIXES = (".bed", ".bim", ".fam")


@dataclass
class _PipelineState:
    """Track dense intermediates only until their final downstream consumer."""

    pedigree: Any | None = None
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
        save_options["metadata"] = metadata
    save_matrix(matrix, ids, filename, **save_options)


def _source_record(matrix_kind: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Build the common provenance record used by composed matrices."""

    return {"matrix_kind": matrix_kind, "metadata": dict(metadata)}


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


def _run_pedigree_stage(
    state: _PipelineState,
    pedigree_file: str | None,
    out_prefix: str,
    output_format: str,
) -> None:
    if pedigree_file and os.path.exists(pedigree_file):
        log("=== 开始构建 A 矩阵 ===")
        state.pedigree = renumber_pedigree(load_pedigree(pedigree_file))
        state.additive, state.additive_ids = build_a_matrix_tabular(state.pedigree)
        state.additive_metadata = {"method": "tabular"}
        _save_built_matrix(
            state.additive,
            state.additive_ids,
            f"{out_prefix}_A.{output_format}",
            "A",
            state.additive_metadata,
        )

        log("=== 开始构建 D_A 矩阵 (基于系谱的显性矩阵) ===")
        (
            state.pedigree_dominance,
            state.pedigree_dominance_ids,
        ) = build_d_matrix_from_pedigree(state.pedigree)
        state.pedigree_dominance_metadata = {"method": "pedigree_dominance"}
        _save_built_matrix(
            state.pedigree_dominance,
            state.pedigree_dominance_ids,
            f"{out_prefix}_DA.{output_format}",
            "D_A",
            state.pedigree_dominance_metadata,
        )
        state.pedigree = None
    elif pedigree_file:
        raise FileNotFoundError(f"系谱文件不存在: {pedigree_file}")


def _run_genomic_stage(
    state: _PipelineState,
    bfile_prefix: str | None,
    out_prefix: str,
    bending: float,
    dg_bending: float,
    build_de: bool,
    output_format: str,
) -> None:
    if not bfile_prefix:
        return

    has_plink = os.path.exists(bfile_prefix + ".bed")
    has_direct = os.path.exists(bfile_prefix)
    if has_plink:
        log("=== 开始构建 G 矩阵 ===")
        state.genomic, state.genomic_ids = build_g_matrix_vanraden(
            bfile_prefix, bending_val=bending
        )
        state.genomic_metadata = {
            "method": "VanRaden1",
            "bending_val": float(bending),
            "block_size": 2048,
        }
        _save_built_matrix(
            state.genomic,
            state.genomic_ids,
            f"{out_prefix}_G.{output_format}",
            "G",
            state.genomic_metadata,
        )
    elif not has_direct:
        raise FileNotFoundError(f"PLINK 文件不存在: {bfile_prefix}.bed")

    if build_de and (has_plink or has_direct):
        log("=== 开始构建 D_G 矩阵 (基于基因组的显性矩阵) ===")
        (
            state.genomic_dominance,
            state.genomic_dominance_ids,
        ) = build_d_matrix_vitezica(bfile_prefix, bending_val=dg_bending)
        state.genomic_dominance_metadata = {
            "method": "Vitezica",
            "bending_val": float(dg_bending),
            "block_size": 2048,
        }
        _save_built_matrix(
            state.genomic_dominance,
            state.genomic_dominance_ids,
            f"{out_prefix}_DG.{output_format}",
            "D_G",
            state.genomic_dominance_metadata,
        )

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
                "sources": {
                    "G": _source_record("G", state.genomic_metadata),
                },
            },
        )
        del epistatic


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
                "tau": float(tau),
                "omega": float(omega),
                "use_float32": bool(use_float32),
                "lambda_reg": float(lambda_reg),
                "sources": {
                    "A": _source_record("A", state.additive_metadata),
                    "G": _source_record("G", state.genomic_metadata),
                },
            },
        )
        del single_step, single_step_ids, builder
        state.additive = None
        state.additive_ids = None
        state.additive_metadata = None
        state.genomic = None
        state.genomic_ids = None
        state.genomic_metadata = None
    elif pedigree_file and bfile_prefix:
        log("跳过 H 矩阵构建 (需要同时成功生成 A 和 G)。")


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
                "tau": float(tau),
                "omega": float(omega),
                "use_float32": bool(use_float32),
                "lambda_reg": float(lambda_reg),
                "sources": {
                    "D_A": _source_record("D_A", state.pedigree_dominance_metadata),
                    "D_G": _source_record("D_G", state.genomic_dominance_metadata),
                },
            },
        )
        del single_step_dominance, single_step_dominance_ids
        state.pedigree_dominance = None
        state.pedigree_dominance_ids = None
        state.pedigree_dominance_metadata = None
        state.genomic_dominance = None
        state.genomic_dominance_ids = None
        state.genomic_dominance_metadata = None
    elif build_de and pedigree_file and bfile_prefix:
        log("跳过 H_D 矩阵构建 (需要同时成功生成 D_A 和 D_G)。")


def _run_single_step_stages(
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
    """Build ``A -> D_A -> G -> D_G -> E -> H -> H_D`` when inputs permit.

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

    _validate_pipeline_inputs(pedigree_file, bfile_prefix, build_de)

    output_directory = os.path.dirname(out_prefix)
    if output_directory and not os.path.exists(output_directory):
        log(f"创建输出目录: {output_directory}")
        os.makedirs(output_directory, exist_ok=True)

    state = _PipelineState()
    _run_pedigree_stage(state, pedigree_file, out_prefix, output_format)
    _run_genomic_stage(
        state,
        bfile_prefix,
        out_prefix,
        bending,
        dg_bending,
        build_de,
        output_format,
    )
    _run_single_step_stages(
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


__all__ = ["run_matrix_pipeline"]
