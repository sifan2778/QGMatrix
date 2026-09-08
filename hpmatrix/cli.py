"""Command-line interface for relationship-matrix construction."""

from __future__ import annotations

import argparse
import os

from ._logging import log
from .api import build_g_inverse
from .genomic import (
    build_d_matrix_vitezica,
    build_e_matrix_hadamard,
    build_g_matrix_vanraden,
)
from .io import load_matrix_metadata, load_matrix_with_ids, save_matrix
from .linalg import invert_spd
from .pedigree import (
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    load_pedigree,
    renumber_pedigree,
)
from .pipeline import run_matrix_pipeline
from .single_step import HMatrixBuilder, build_hd_matrix

# Retained as one shared mutable object for legacy callers. New code should pass
# paths and parameters explicitly through the CLI or Python API.
CONFIG = {
    "enabled": False,
    "pedigree_file": os.path.expanduser(
        "~/HET01/AGHmatrix实验/AGHmatrix-master/HPmatrix/"
        "simulation_data/sim_pedigree.txt"
    ),
    "plink_prefix": os.path.expanduser(
        "~/HET01/AGHmatrix实验/AGHmatrix-master/HPmatrix/simulation_data/sim_genotype"
    ),
    "out_prefix": os.path.expanduser(
        "~/HET01/AGHmatrix实验/AGHmatrix-master/HPmatrix/output_results/matrix"
    ),
    "tau": 1.0,
    "omega": 1.0,
    "lambda_reg": 0.0,
    "bending": 0.05,
    "dg_bending": 0.0,
    "output_format": "csv",
    "run_smart": False,
    "build_DE": True,
}


def run_from_config() -> None:
    """Run the legacy pipeline from the mutable module-level ``CONFIG``."""

    log("=== 使用脚本内部配置 (CONFIG) 运行 ===")
    run_matrix_pipeline(
        pedigree_file=CONFIG.get("pedigree_file"),
        bfile_prefix=CONFIG.get("plink_prefix"),
        out_prefix=CONFIG.get("out_prefix", "output"),
        tau=CONFIG.get("tau", 1.0),
        omega=CONFIG.get("omega", 1.0),
        bending=CONFIG.get("bending", 0.01),
        use_float32=bool(CONFIG.get("use_float32", False)),
        build_de=bool(CONFIG.get("build_DE", True)),
        lambda_reg=CONFIG.get("lambda_reg", 0.0),
        output_format=CONFIG.get("output_format", "csv"),
        dg_bending=CONFIG.get("dg_bending", 0.0),
    )


def _add_output_argument(command_parser: argparse.ArgumentParser) -> None:
    command_parser.add_argument(
        "--out", required=True, help="Output matrix path (.csv/.npy/.npz)"
    )


def _add_single_step_options(command_parser: argparse.ArgumentParser) -> None:
    command_parser.add_argument(
        "--tau", type=float, default=1.0, help="Tau scaling factor (default 1.0)"
    )
    command_parser.add_argument(
        "--omega", type=float, default=1.0, help="Omega weight (default 1.0)"
    )
    command_parser.add_argument(
        "--use_float32", action="store_true", help="Use float32 to save memory"
    )
    _add_lambda_reg_argument(command_parser)


def _add_lambda_reg_argument(command_parser: argparse.ArgumentParser) -> None:
    command_parser.add_argument(
        "--lambda_reg",
        type=float,
        default=0.0,
        help=(
            "Legacy compatibility ridge added to both pedigree and genomic "
            "target blocks; 0 uses the canonical formula (default 0)"
        ),
    )


def _add_pipeline_output_options(command_parser: argparse.ArgumentParser) -> None:
    command_parser.add_argument(
        "--output-format",
        choices=("csv", "npy", "npz"),
        default="csv",
        help="Format for every pipeline matrix (default csv)",
    )
    command_parser.add_argument(
        "--dg-bending",
        type=float,
        default=0.0,
        help="Diagonal bending applied to D_G (default 0)",
    )


def _save_built_matrix(matrix, ids, output_path, matrix_kind, metadata) -> None:
    """Persist one CLI result using the same NPZ provenance schema as the API."""

    save_options = {"matrix_name": matrix_kind}
    if os.path.splitext(os.fspath(output_path))[1].casefold() == ".npz":
        save_options["metadata"] = metadata
    save_matrix(matrix, ids, output_path, **save_options)


def _load_expected_matrix(path, expected_kind):
    """Load one composed-matrix input and reject labelled type confusion."""

    metadata = load_matrix_metadata(path)
    stored_kind = metadata.get("matrix_kind") or metadata.get("matrix_name")
    if stored_kind is not None and stored_kind != expected_kind:
        raise ValueError(
            f"输入矩阵类型应为 {expected_kind!r}；NPZ 中保存的是 {stored_kind!r}"
        )
    matrix, ids = load_matrix_with_ids(path, matrix_name=expected_kind)
    source = {
        "matrix_kind": expected_kind,
        "metadata": metadata,
    }
    return matrix, ids, source


def _register_build_a(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_A", help="Construct Pedigree (A) Matrix"
    )
    command_parser.add_argument(
        "--pedigree", required=True, help="Path to pedigree file (ID Sire Dam)"
    )
    _add_output_argument(command_parser)


def _register_build_g(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_G", help="Construct Genomic (G) Matrix"
    )
    command_parser.add_argument(
        "--bfile", required=True, help="PLINK binary prefix (without extension)"
    )
    _add_output_argument(command_parser)
    command_parser.add_argument(
        "--bending",
        type=float,
        default=0.01,
        help="Bending value for invertibility (default 0.01)",
    )


def _register_build_g_inverse(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_G_inverse",
        help="Construct an exact Genomic (G) inverse from PLINK genotypes",
    )
    command_parser.add_argument(
        "--bfile", required=True, help="PLINK binary prefix (without extension)"
    )
    _add_output_argument(command_parser)
    command_parser.add_argument(
        "--bending",
        type=float,
        default=0.01,
        help="Bending/ridge included in G (default 0.01)",
    )
    command_parser.add_argument(
        "--lambda-reg",
        "--lambda_reg",
        dest="lambda_reg",
        type=float,
        default=0.0,
        help="Additional diagonal regularization applied for inversion (default 0)",
    )
    command_parser.add_argument(
        "--method",
        choices=("auto", "cholesky", "woodbury"),
        default="auto",
        help=(
            "Inverse backend; auto uses Woodbury only when total ridge is positive "
            "and 2*effective_markers < individuals (default auto)"
        ),
    )
    command_parser.add_argument(
        "--block-size",
        type=int,
        default=2048,
        help="PLINK marker block size (default 2048)",
    )


def _register_build_da(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_DA", help="Construct Pedigree Dominance Matrix (D_A)"
    )
    command_parser.add_argument(
        "--pedigree", required=True, help="Path to pedigree file (ID Sire Dam)"
    )
    _add_output_argument(command_parser)


def _register_build_h(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_H", help="Construct Single-Step (H) Matrix"
    )
    command_parser.add_argument(
        "--amatrix", required=True, help="Path to A matrix (.csv/.npy/.npz)"
    )
    command_parser.add_argument(
        "--gmatrix", required=True, help="Path to G matrix (.csv/.npy/.npz)"
    )
    _add_output_argument(command_parser)
    _add_single_step_options(command_parser)


def _add_build_dg_arguments(command_parser: argparse.ArgumentParser) -> None:
    """Add the shared canonical/legacy genomic-dominance arguments."""
    command_parser.add_argument(
        "--bfile", required=True, help="PLINK binary prefix (without extension)"
    )
    _add_output_argument(command_parser)
    command_parser.add_argument(
        "--bending",
        type=float,
        default=0.0,
        help="Diagonal bending value (default 0)",
    )


def _register_build_dg(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_DG", help="Construct Genomic Dominance (D_G) Matrix"
    )
    _add_build_dg_arguments(command_parser)


def _register_build_d(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_D", help="Construct Dominance (D) Matrix"
    )
    _add_build_dg_arguments(command_parser)


def _register_build_hd(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_HD", help="Construct Single-Step Dominance Matrix (H_D)"
    )
    command_parser.add_argument(
        "--damatrix", required=True, help="Path to D_A matrix (.csv/.npy/.npz)"
    )
    command_parser.add_argument(
        "--dgmatrix", required=True, help="Path to D_G matrix (.csv/.npy/.npz)"
    )
    _add_output_argument(command_parser)
    _add_single_step_options(command_parser)


def _register_build_e(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "build_E", help="Construct Epistasis (E) Matrix"
    )
    command_parser.add_argument(
        "--gmatrix", required=True, help="Path to G matrix (.csv/.npy/.npz)"
    )
    _add_output_argument(command_parser)


def _register_invert(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "invert", help="Invert a relationship matrix"
    )
    command_parser.add_argument(
        "--matrix",
        required=True,
        help="Input matrix path (.csv/.npy/.npz)",
    )
    _add_output_argument(command_parser)
    command_parser.add_argument(
        "--matrix-name",
        default=None,
        help="Logical matrix name; inferred from HPmatrix NPZ metadata when omitted",
    )
    command_parser.add_argument(
        "--lambda_reg",
        type=float,
        default=0.0,
        help="Non-negative diagonal regularization (default 0)",
    )
    command_parser.add_argument(
        "--fallback",
        choices=("raise", "pinv"),
        default="raise",
        help="Cholesky failure policy (default raise)",
    )


def _register_run_smart(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "run_smart",
        help="Smart build: automatically detects input file types and builds appropriate matrices",
    )
    command_parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="List of input files (pedigree.txt, plink_prefix, etc.)",
    )
    command_parser.add_argument(
        "--out_prefix", required=True, help="Output file prefix"
    )
    command_parser.add_argument(
        "--tau", type=float, default=1.0, help="Tau scaling factor for H (default 1.0)"
    )
    command_parser.add_argument(
        "--omega", type=float, default=1.0, help="Omega weight for H (default 1.0)"
    )
    command_parser.add_argument(
        "--bending", type=float, default=0.01, help="Bending value for G (default 0.01)"
    )
    command_parser.add_argument(
        "--use_float32", action="store_true", help="Use float32 to save memory"
    )
    _add_lambda_reg_argument(command_parser)
    _add_pipeline_output_options(command_parser)


def _register_run_all(subparsers) -> None:
    command_parser = subparsers.add_parser(
        "run_all", help="Build A, D_A, G, D_G, E, H and H_D in one run"
    )
    command_parser.add_argument(
        "--pedigree", required=True, help="Path to pedigree file (ID Sire Dam)"
    )
    command_parser.add_argument(
        "--bfile", required=True, help="PLINK binary prefix (without extension)"
    )
    command_parser.add_argument(
        "--out_prefix", required=True, help="Output file prefix"
    )
    command_parser.add_argument(
        "--tau",
        type=float,
        default=1.0,
        help="Tau scaling factor for H/H_D (default 1.0)",
    )
    command_parser.add_argument(
        "--omega",
        type=float,
        default=1.0,
        help="Omega weight for H/H_D (default 1.0)",
    )
    command_parser.add_argument(
        "--bending", type=float, default=0.01, help="Bending value for G (default 0.01)"
    )
    command_parser.add_argument(
        "--use_float32", action="store_true", help="Use float32 to save memory"
    )
    _add_lambda_reg_argument(command_parser)
    _add_pipeline_output_options(command_parser)


def build_parser() -> argparse.ArgumentParser:
    """Create the legacy-compatible argument parser."""

    parser = argparse.ArgumentParser(
        description="Unified Matrix Builder (A, D_A, G, D_G, E, H, H_D)"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    registrars = (
        _register_build_a,
        _register_build_g,
        _register_build_g_inverse,
        _register_build_da,
        _register_build_h,
        _register_build_dg,
        _register_build_d,
        _register_build_hd,
        _register_build_e,
        _register_invert,
        _register_run_smart,
        _register_run_all,
    )
    for register in registrars:
        register(subparsers)
    return parser


def _run_smart(args: argparse.Namespace) -> None:
    pedigree_file = None
    bfile_prefix = None
    for candidate in args.input:
        normalized_candidate = candidate.casefold()
        if normalized_candidate.endswith((".bed", ".bim", ".fam")):
            prefix = os.path.splitext(candidate)[0]
            if bfile_prefix and bfile_prefix != prefix:
                log(
                    "警告: 检测到多个 PLINK 文件前缀 "
                    f"({bfile_prefix}, {prefix})，使用第一个。"
                )
            else:
                bfile_prefix = prefix
        elif normalized_candidate.endswith((".txt", ".ped", ".csv")):
            pedigree_file = candidate
        elif (
            os.path.exists(candidate + ".bed")
            and os.path.exists(candidate + ".bim")
            and os.path.exists(candidate + ".fam")
        ):
            bfile_prefix = candidate
        elif os.path.exists(candidate):
            pedigree_file = candidate

    if not pedigree_file and not bfile_prefix:
        log(
            "错误: 无法识别输入文件类型。请提供有效的系谱文件 "
            "(.txt/.csv) 或 PLINK 文件 (.bed/.bim/.fam)。"
        )
        raise SystemExit(1)

    log(f"检测到的输入: 系谱文件={pedigree_file}, PLINK前缀={bfile_prefix}")
    run_matrix_pipeline(
        pedigree_file=pedigree_file,
        bfile_prefix=bfile_prefix,
        out_prefix=args.out_prefix,
        tau=args.tau,
        omega=args.omega,
        bending=args.bending,
        use_float32=args.use_float32,
        build_de=True,
        lambda_reg=args.lambda_reg,
        output_format=getattr(args, "output_format", "csv"),
        dg_bending=getattr(args, "dg_bending", 0.0),
    )


def _handle_build_a(args: argparse.Namespace) -> None:
    pedigree = renumber_pedigree(load_pedigree(args.pedigree))
    matrix, ids = build_a_matrix_tabular(pedigree)
    _save_built_matrix(matrix, ids, args.out, "A", {"method": "tabular"})


def _handle_build_g(args: argparse.Namespace) -> None:
    matrix, ids = build_g_matrix_vanraden(args.bfile, bending_val=args.bending)
    _save_built_matrix(
        matrix,
        ids,
        args.out,
        "G",
        {
            "method": "VanRaden1",
            "bending_val": float(args.bending),
            "block_size": 2048,
        },
    )


def _handle_build_g_inverse(args: argparse.Namespace) -> None:
    result = build_g_inverse(
        args.bfile,
        bending_val=args.bending,
        block_size=args.block_size,
        inverse_method=args.method,
        lambda_reg=args.lambda_reg,
        output_path=args.out,
    )
    diagnostics = result.diagnostics
    assert diagnostics is not None
    log(
        "G inverse complete: "
        f"requested={result.metadata['requested_inverse_method']}, "
        f"selected={diagnostics.method}, rank={diagnostics.rank}, "
        f"reason={result.metadata['selection_reason']}, "
        f"residual_frobenius={diagnostics.residual_frobenius:.6e}, "
        f"residual_max={diagnostics.residual_max:.6e}"
    )


def _handle_build_da(args: argparse.Namespace) -> None:
    pedigree = renumber_pedigree(load_pedigree(args.pedigree))
    matrix, ids = build_d_matrix_from_pedigree(pedigree)
    _save_built_matrix(
        matrix,
        ids,
        args.out,
        "D_A",
        {"method": "pedigree_dominance"},
    )


def _handle_build_h(args: argparse.Namespace) -> None:
    additive, additive_ids, additive_source = _load_expected_matrix(args.amatrix, "A")
    genomic, genomic_ids, genomic_source = _load_expected_matrix(args.gmatrix, "G")
    matrix, ids = HMatrixBuilder(additive, additive_ids, genomic, genomic_ids).compute(
        tau=args.tau,
        omega=args.omega,
        use_float32=args.use_float32,
        lambda_reg=args.lambda_reg,
    )
    _save_built_matrix(
        matrix,
        ids,
        args.out,
        "H",
        {
            "method": "Martini",
            "tau": float(args.tau),
            "omega": float(args.omega),
            "use_float32": bool(args.use_float32),
            "lambda_reg": float(args.lambda_reg),
            "sources": {"A": additive_source, "G": genomic_source},
        },
    )


def _handle_build_d(args: argparse.Namespace) -> None:
    log(f"Building D_G matrix from: {args.bfile}")
    matrix, ids = build_d_matrix_vitezica(
        args.bfile,
        bending_val=args.bending,
    )
    _save_built_matrix(
        matrix,
        ids,
        args.out,
        "D_G",
        {
            "method": "Vitezica",
            "bending_val": float(args.bending),
            "block_size": 2048,
        },
    )


def _handle_build_hd(args: argparse.Namespace) -> None:
    pedigree_dominance, pedigree_ids, pedigree_source = _load_expected_matrix(
        args.damatrix, "D_A"
    )
    genomic_dominance, genomic_ids, genomic_source = _load_expected_matrix(
        args.dgmatrix, "D_G"
    )
    matrix, ids = build_hd_matrix(
        pedigree_dominance,
        pedigree_ids,
        genomic_dominance,
        genomic_ids,
        tau=args.tau,
        omega=args.omega,
        use_float32=args.use_float32,
        lambda_reg=args.lambda_reg,
    )
    _save_built_matrix(
        matrix,
        ids,
        args.out,
        "H_D",
        {
            "method": "Martini",
            "tau": float(args.tau),
            "omega": float(args.omega),
            "use_float32": bool(args.use_float32),
            "lambda_reg": float(args.lambda_reg),
            "sources": {"D_A": pedigree_source, "D_G": genomic_source},
        },
    )


def _handle_build_e(args: argparse.Namespace) -> None:
    genomic, ids, source = _load_expected_matrix(args.gmatrix, "G")
    _save_built_matrix(
        build_e_matrix_hadamard(genomic),
        ids,
        args.out,
        "E",
        {"method": "Hadamard", "sources": {"G": source}},
    )


def _handle_invert(args: argparse.Namespace) -> None:
    input_metadata = load_matrix_metadata(args.matrix)
    stored_matrix_name = input_metadata.get("matrix_kind") or input_metadata.get(
        "matrix_name"
    )
    if (
        args.matrix_name is not None
        and stored_matrix_name is not None
        and args.matrix_name != stored_matrix_name
    ):
        raise ValueError(
            f"--matrix-name {args.matrix_name!r} 与输入 NPZ 的矩阵类型 "
            f"{stored_matrix_name!r} 不一致"
        )
    matrix_name = args.matrix_name or stored_matrix_name or "matrix"
    matrix, ids = load_matrix_with_ids(
        args.matrix,
        matrix_name=matrix_name,
    )
    result = invert_spd(
        matrix,
        lambda_reg=args.lambda_reg,
        fallback=args.fallback,
    )
    log(
        f"Inverse complete: method={result.method}, rank={result.rank}, "
        f"lambda_reg={result.lambda_reg:g}, "
        f"residual_frobenius={result.residual_frobenius:.6e}, "
        f"residual_max={result.residual_max:.6e}"
    )
    output_matrix_name = f"{matrix_name}_inverse"
    metadata = {
        "matrix_kind": output_matrix_name,
        "source": {
            "matrix_kind": matrix_name,
            "metadata": input_metadata,
        },
        "operation": "inverse",
        "inverse_method": result.method,
        "rank": result.rank,
        "residual_frobenius": result.residual_frobenius,
        "residual_max": result.residual_max,
        "lambda_reg": result.lambda_reg,
        "fallback": result.fallback,
        "fallback_used": result.fallback_used,
    }
    save_options = {"matrix_name": output_matrix_name}
    if os.path.splitext(os.fspath(args.out))[1].lower() == ".npz":
        save_options["metadata"] = metadata
    save_matrix(result.inverse, ids, args.out, **save_options)


def _handle_run_all(args: argparse.Namespace) -> None:
    run_matrix_pipeline(
        pedigree_file=args.pedigree,
        bfile_prefix=args.bfile,
        out_prefix=args.out_prefix,
        tau=args.tau,
        omega=args.omega,
        bending=args.bending,
        use_float32=args.use_float32,
        build_de=True,
        lambda_reg=args.lambda_reg,
        output_format=getattr(args, "output_format", "csv"),
        dg_bending=getattr(args, "dg_bending", 0.0),
    )


def _dispatch_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    handlers = {
        "build_A": _handle_build_a,
        "build_G": _handle_build_g,
        "build_G_inverse": _handle_build_g_inverse,
        "build_DA": _handle_build_da,
        "build_H": _handle_build_h,
        "build_DG": _handle_build_d,
        "build_D": _handle_build_d,
        "build_HD": _handle_build_hd,
        "build_E": _handle_build_e,
        "invert": _handle_invert,
        "run_all": _handle_run_all,
        "run_smart": _run_smart,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        return
    handler(args)


def main() -> None:
    """Dispatch the legacy CLI."""

    if CONFIG.get("enabled", False):
        run_from_config()
        return
    parser = build_parser()
    _dispatch_command(parser.parse_args(), parser)


__all__ = ["CONFIG", "build_parser", "main", "run_from_config"]
