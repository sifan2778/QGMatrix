import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import qgmatrix.cli as cli
from qgmatrix.io import load_matrix_metadata, load_matrix_with_ids

_PARSER_CASES = (
    (
        ["build_A", "--pedigree", "ped.txt", "--out", "A.npy"],
        {"command": "build_A", "pedigree": "ped.txt", "out": "A.npy"},
    ),
    (
        ["build_A_inverse", "--pedigree", "ped.txt", "--out", "A_inv.npz"],
        {
            "command": "build_A_inverse",
            "pedigree": "ped.txt",
            "out": "A_inv.npz",
            "max_residual": 1e-8,
        },
    ),
    (
        ["build_G", "--bfile", "geno", "--out", "G.npy"],
        {"command": "build_G", "bfile": "geno", "out": "G.npy", "bending": 0.01},
    ),
    (
        ["build_G_inverse", "--bfile", "geno", "--out", "G_inverse.npz"],
        {
            "command": "build_G_inverse",
            "bfile": "geno",
            "out": "G_inverse.npz",
            "bending": 0.01,
            "lambda_reg": 0.0,
            "method": "auto",
            "block_size": 2048,
            "max_residual": 1e-8,
        },
    ),
    (
        ["build_DG_inverse", "--genotype", "geno.csv", "--out", "DG_inv.npz"],
        {
            "command": "build_DG_inverse",
            "genotype_source": "geno.csv",
            "out": "DG_inv.npz",
            "bending": 0.0,
            "lambda_reg": 0.0,
            "method": "auto",
            "block_size": 2048,
            "max_residual": 1e-8,
        },
    ),
    (
        ["build_DA", "--pedigree", "ped.txt", "--out", "DA.npy"],
        {"command": "build_DA", "pedigree": "ped.txt", "out": "DA.npy"},
    ),
    (
        ["build_DA_inverse", "--pedigree", "ped.txt", "--out", "DA_inv.npz"],
        {
            "command": "build_DA_inverse",
            "pedigree": "ped.txt",
            "out": "DA_inv.npz",
            "method": "auto",
            "lambda_reg": 0.0,
            "fallback": "raise",
            "max_residual": 1e-8,
        },
    ),
    (
        [
            "build_H",
            "--amatrix",
            "A.npy",
            "--gmatrix",
            "G.npy",
            "--out",
            "H.npy",
        ],
        {
            "command": "build_H",
            "amatrix": "A.npy",
            "gmatrix": "G.npy",
            "out": "H.npy",
            "tau": 1.0,
            "omega": 1.0,
            "use_float32": False,
            "lambda_reg": 0.0,
        },
    ),
    (
        [
            "build_H_inverse",
            "--amatrix",
            "A.npy",
            "--gmatrix",
            "G.npy",
            "--out",
            "H_inv.npz",
        ],
        {
            "command": "build_H_inverse",
            "amatrix": "A.npy",
            "gmatrix": "G.npy",
            "out": "H_inv.npz",
            "tau": 1.0,
            "omega": 1.0,
            "ainverse": None,
            "ginverse": None,
            "a22inverse": None,
            "trust_provided_inverses": False,
            "max_residual": 1e-8,
        },
    ),
    (
        ["build_DG", "--bfile", "geno", "--out", "DG.npy"],
        {
            "command": "build_DG",
            "bfile": "geno",
            "out": "DG.npy",
            "bending": 0.0,
        },
    ),
    (
        ["build_D", "--bfile", "geno", "--out", "DG.npy"],
        {
            "command": "build_D",
            "bfile": "geno",
            "out": "DG.npy",
            "bending": 0.0,
        },
    ),
    (
        [
            "build_HD",
            "--damatrix",
            "DA.npy",
            "--dgmatrix",
            "DG.npy",
            "--out",
            "HD.npy",
        ],
        {
            "command": "build_HD",
            "damatrix": "DA.npy",
            "dgmatrix": "DG.npy",
            "out": "HD.npy",
            "tau": 1.0,
            "omega": 1.0,
            "use_float32": False,
            "lambda_reg": 0.0,
        },
    ),
    (
        [
            "build_HD_inverse",
            "--damatrix",
            "DA.npy",
            "--dgmatrix",
            "DG.npy",
            "--out",
            "HD_inv.npz",
        ],
        {
            "command": "build_HD_inverse",
            "damatrix": "DA.npy",
            "dgmatrix": "DG.npy",
            "out": "HD_inv.npz",
            "tau": 1.0,
            "omega": 1.0,
            "dainverse": None,
            "dginverse": None,
            "da22inverse": None,
            "trust_provided_inverses": False,
            "max_residual": 1e-8,
        },
    ),
    (
        ["build_E", "--gmatrix", "G.npy", "--out", "E.npy"],
        {"command": "build_E", "gmatrix": "G.npy", "out": "E.npy"},
    ),
    (
        ["invert", "--matrix", "G.npz", "--out", "G_inv.npz"],
        {
            "command": "invert",
            "matrix": "G.npz",
            "out": "G_inv.npz",
            "matrix_name": None,
            "lambda_reg": 0.0,
            "fallback": "raise",
            "max_residual": 1e-8,
        },
    ),
    (
        ["run_smart", "--input", "ped.txt", "geno.bed", "--out_prefix", "matrix"],
        {
            "command": "run_smart",
            "input": ["ped.txt", "geno.bed"],
            "out_prefix": "matrix",
            "tau": 1.0,
            "omega": 1.0,
            "bending": 0.01,
            "use_float32": False,
            "lambda_reg": 0.0,
            "output_format": "csv",
            "dg_bending": 0.0,
        },
    ),
    (
        [
            "run_all",
            "--pedigree",
            "ped.txt",
            "--bfile",
            "geno",
            "--out_prefix",
            "matrix",
        ],
        {
            "command": "run_all",
            "pedigree": "ped.txt",
            "bfile": "geno",
            "out_prefix": "matrix",
            "tau": 1.0,
            "omega": 1.0,
            "bending": 0.01,
            "use_float32": False,
            "lambda_reg": 0.0,
            "output_format": "csv",
            "dg_bending": 0.0,
        },
    ),
)


@pytest.mark.parametrize(("arguments", "expected"), _PARSER_CASES)
def test_build_parser_preserves_subcommands_and_defaults(arguments, expected):
    assert vars(cli.build_parser().parse_args(arguments)) == expected


def test_build_parser_preserves_custom_help_text():
    parser = cli.build_parser()
    subcommands = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )

    assert parser.description == (
        "Quantitative Genetics Matrix Toolkit: build and invert "
        "A, D_A, G, D_G, E, H, and H_D"
    )
    assert subcommands.help == "Available commands"
    assert [(action.dest, action.help) for action in subcommands._choices_actions] == [
        ("build_A", "Construct Pedigree (A) Matrix"),
        (
            "build_A_inverse",
            "Construct an exact pedigree A inverse directly with Henderson's rule",
        ),
        ("build_G", "Construct Genomic (G) Matrix"),
        (
            "build_G_inverse",
            "Construct an exact Genomic (G) inverse from PLINK genotypes",
        ),
        (
            "build_DG_inverse",
            "Construct an exact genomic dominance (D_G) inverse from genotypes",
        ),
        ("build_DA", "Construct Pedigree Dominance Matrix (D_A)"),
        (
            "build_DA_inverse",
            "Construct an exact pedigree D_A inverse with adaptive compression",
        ),
        ("build_H", "Construct Single-Step (H) Matrix"),
        (
            "build_H_inverse",
            "Construct canonical H inverse directly from A and G components",
        ),
        ("build_DG", "Construct Genomic Dominance (D_G) Matrix"),
        ("build_D", "Construct Dominance (D) Matrix"),
        ("build_HD", "Construct Single-Step Dominance Matrix (H_D)"),
        (
            "build_HD_inverse",
            "Construct canonical H_D inverse directly from D_A and D_G components",
        ),
        ("build_E", "Construct Epistasis (E) Matrix"),
        ("invert", "Invert a relationship matrix"),
        (
            "run_smart",
            "Smart build: automatically detects input file types and builds appropriate matrices",
        ),
        ("run_all", "Build A, D_A, G, D_G, E, H and H_D in one run"),
    ]

    expected_option_help = {
        "build_A": {
            "pedigree": "Path to pedigree file (ID Sire Dam)",
            "out": "Output matrix path (.csv/.npy/.npz)",
        },
        "build_A_inverse": {
            "pedigree": "Path to pedigree file (ID Sire Dam)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "max_residual": (
                "Maximum accepted inverse identity residual (default 1e-8)"
            ),
        },
        "build_G": {
            "bfile": "PLINK binary prefix (without extension)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "bending": "Bending value for invertibility (default 0.01)",
        },
        "build_G_inverse": {
            "bfile": "PLINK binary prefix (without extension)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "bending": "Bending/ridge included in G (default 0.01)",
            "lambda_reg": (
                "Additional diagonal regularization applied for inversion (default 0)"
            ),
            "method": (
                "Inverse backend; auto uses Woodbury only when total ridge is positive "
                "and 2*effective_markers < individuals (default auto)"
            ),
            "block_size": "PLINK marker block size (default 2048)",
            "max_residual": (
                "Maximum accepted inverse identity residual (default 1e-8)"
            ),
        },
        "build_DG_inverse": {
            "genotype_source": "PLINK binary prefix or genotype CSV",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "bending": "Bending/ridge included in D_G (default 0)",
            "lambda_reg": (
                "Additional diagonal regularization applied for inversion (default 0)"
            ),
            "method": (
                "Inverse backend; auto uses Woodbury only when total ridge is positive "
                "and 2*effective_markers < individuals (default auto)"
            ),
            "block_size": "Marker block size for PLINK or CSV input (default 2048)",
            "max_residual": (
                "Maximum accepted inverse identity residual (default 1e-8)"
            ),
        },
        "build_DA": {
            "pedigree": "Path to pedigree file (ID Sire Dam)",
            "out": "Output matrix path (.csv/.npy/.npz)",
        },
        "build_DA_inverse": {
            "pedigree": "Path to pedigree file (ID Sire Dam)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "method": (
                "Inverse backend; auto uses full-sib compression when "
                "2*classes < individuals (default auto)"
            ),
            "lambda_reg": "Non-negative diagonal regularization (default 0)",
            "fallback": "Cholesky failure policy (default raise)",
            "max_residual": (
                "Maximum accepted inverse identity residual (default 1e-8)"
            ),
        },
        "build_H": {
            "amatrix": "Path to A matrix (.csv/.npy/.npz)",
            "gmatrix": "Path to G matrix (.csv/.npy/.npz)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "tau": "Tau scaling factor (default 1.0)",
            "omega": "Omega weight (default 1.0)",
            "use_float32": "Use float32 to save memory",
            "lambda_reg": (
                "Legacy compatibility ridge added to both pedigree and genomic "
                "target blocks; 0 uses the canonical formula (default 0)"
            ),
        },
        "build_H_inverse": {
            "amatrix": "Path to A matrix (.csv/.npy/.npz)",
            "gmatrix": "Path to G matrix (.csv/.npy/.npz)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "tau": "Tau scaling factor (default 1.0)",
            "omega": "Omega weight (default 1.0)",
            "ainverse": "Optional precomputed full pedigree-component inverse",
            "ginverse": "Optional precomputed genomic-component inverse",
            "a22inverse": (
                "Optional inverse of the genotyped pedigree principal block"
            ),
            "trust_provided_inverses": (
                "Allow legacy/raw precomputed inverse inputs without verifiable "
                "source fingerprints"
            ),
            "max_residual": (
                "Maximum accepted inverse identity residual (default 1e-8)"
            ),
        },
        "build_DG": {
            "bfile": "PLINK binary prefix or genotype CSV",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "bending": "Diagonal bending value (default 0)",
        },
        "build_D": {
            "bfile": "PLINK binary prefix or genotype CSV",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "bending": "Diagonal bending value (default 0)",
        },
        "build_HD": {
            "damatrix": "Path to D_A matrix (.csv/.npy/.npz)",
            "dgmatrix": "Path to D_G matrix (.csv/.npy/.npz)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "tau": "Tau scaling factor (default 1.0)",
            "omega": "Omega weight (default 1.0)",
            "use_float32": "Use float32 to save memory",
            "lambda_reg": (
                "Legacy compatibility ridge added to both pedigree and genomic "
                "target blocks; 0 uses the canonical formula (default 0)"
            ),
        },
        "build_HD_inverse": {
            "damatrix": "Path to D_A matrix (.csv/.npy/.npz)",
            "dgmatrix": "Path to D_G matrix (.csv/.npy/.npz)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "tau": "Tau scaling factor (default 1.0)",
            "omega": "Omega weight (default 1.0)",
            "dainverse": "Optional precomputed full pedigree-component inverse",
            "dginverse": "Optional precomputed genomic-component inverse",
            "da22inverse": (
                "Optional inverse of the genotyped pedigree principal block"
            ),
            "trust_provided_inverses": (
                "Allow legacy/raw precomputed inverse inputs without verifiable "
                "source fingerprints"
            ),
            "max_residual": (
                "Maximum accepted inverse identity residual (default 1e-8)"
            ),
        },
        "build_E": {
            "gmatrix": "Path to G matrix (.csv/.npy/.npz)",
            "out": "Output matrix path (.csv/.npy/.npz)",
        },
        "invert": {
            "matrix": "Input matrix path (.csv/.npy/.npz)",
            "out": "Output matrix path (.csv/.npy/.npz)",
            "matrix_name": (
                "Logical matrix name; inferred from Quantitative Genetics Matrix Toolkit NPZ metadata when omitted"
            ),
            "lambda_reg": "Non-negative diagonal regularization (default 0)",
            "fallback": "Cholesky failure policy (default raise)",
            "max_residual": (
                "Maximum accepted inverse identity residual (default 1e-8)"
            ),
        },
        "run_smart": {
            "input": "List of input files (pedigree.txt, plink_prefix, etc.)",
            "out_prefix": "Output file prefix",
            "tau": "Tau scaling factor for H (default 1.0)",
            "omega": "Omega weight for H (default 1.0)",
            "bending": "Bending value for G (default 0.01)",
            "use_float32": "Use float32 to save memory",
            "lambda_reg": (
                "Legacy compatibility ridge added to both pedigree and genomic "
                "target blocks; 0 uses the canonical formula (default 0)"
            ),
            "output_format": "Format for every pipeline matrix (default csv)",
            "dg_bending": "Diagonal bending applied to D_G (default 0)",
        },
        "run_all": {
            "pedigree": "Path to pedigree file (ID Sire Dam)",
            "bfile": "PLINK binary prefix (without extension)",
            "out_prefix": "Output file prefix",
            "tau": "Tau scaling factor for H/H_D (default 1.0)",
            "omega": "Omega weight for H/H_D (default 1.0)",
            "bending": "Bending value for G (default 0.01)",
            "use_float32": "Use float32 to save memory",
            "lambda_reg": (
                "Legacy compatibility ridge added to both pedigree and genomic "
                "target blocks; 0 uses the canonical formula (default 0)"
            ),
            "output_format": "Format for every pipeline matrix (default csv)",
            "dg_bending": "Diagonal bending applied to D_G (default 0)",
        },
    }
    for command, expected in expected_option_help.items():
        actual = {
            action.dest: action.help
            for action in subcommands.choices[command]._actions
            if action.dest != "help"
        }
        assert actual == expected


_HANDLER_NAMES = (
    "_handle_build_a",
    "_handle_build_a_inverse",
    "_handle_build_g",
    "_handle_build_g_inverse",
    "_handle_build_dg_inverse",
    "_handle_build_da",
    "_handle_build_da_inverse",
    "_handle_build_h",
    "_handle_build_h_inverse",
    "_handle_build_d",
    "_handle_build_hd",
    "_handle_build_hd_inverse",
    "_handle_build_e",
    "_handle_invert",
    "_run_smart",
    "_handle_run_all",
)

_EXPECTED_HANDLERS = (
    "_handle_build_a",
    "_handle_build_a_inverse",
    "_handle_build_g",
    "_handle_build_g_inverse",
    "_handle_build_dg_inverse",
    "_handle_build_da",
    "_handle_build_da_inverse",
    "_handle_build_h",
    "_handle_build_h_inverse",
    "_handle_build_d",
    "_handle_build_d",
    "_handle_build_hd",
    "_handle_build_hd_inverse",
    "_handle_build_e",
    "_handle_invert",
    "_run_smart",
    "_handle_run_all",
)

_DISPATCH_CASES = tuple(
    (arguments, handler_name)
    for (arguments, _), handler_name in zip(_PARSER_CASES, _EXPECTED_HANDLERS)
)


@pytest.mark.parametrize(("arguments", "expected_handler"), _DISPATCH_CASES)
def test_main_dispatches_each_subcommand(monkeypatch, arguments, expected_handler):
    calls = []
    for handler_name in _HANDLER_NAMES:
        monkeypatch.setattr(
            cli,
            handler_name,
            lambda args, name=handler_name: calls.append((name, args.command)),
        )
    monkeypatch.setitem(cli.CONFIG, "enabled", False)
    monkeypatch.setattr(sys, "argv", ["build_all_matrices.py", *arguments])

    assert cli.main() is None
    assert calls == [(expected_handler, arguments[0])]


def test_main_without_subcommand_prints_help_and_returns_success(monkeypatch, capsys):
    monkeypatch.setitem(cli.CONFIG, "enabled", False)
    monkeypatch.setattr(sys, "argv", ["build_all_matrices.py"])

    assert cli.main() is None
    output = capsys.readouterr().out
    assert "Quantitative Genetics Matrix Toolkit" in output
    assert "run_smart" in output


def test_main_preserves_argparse_exit_code_for_missing_required_argument(monkeypatch):
    monkeypatch.setitem(cli.CONFIG, "enabled", False)
    monkeypatch.setattr(sys, "argv", ["build_all_matrices.py", "build_A"])

    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_invert_parser_rejects_unknown_fallback():
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(
            [
                "invert",
                "--matrix",
                "G.npz",
                "--out",
                "G_inv.npz",
                "--fallback",
                "silent",
            ]
        )

    assert error.value.code == 2


def test_enabled_config_bypasses_argument_parsing(monkeypatch):
    calls = []
    monkeypatch.setitem(cli.CONFIG, "enabled", True)
    monkeypatch.setattr(cli, "run_from_config", lambda: calls.append("config"))
    monkeypatch.setattr(
        cli,
        "build_parser",
        lambda: pytest.fail("CONFIG mode must bypass argument parsing"),
    )

    assert cli.main() is None
    assert calls == ["config"]


def test_build_a_cli_handler_writes_the_legacy_npy_outputs(monkeypatch, tmp_path):
    pedigree_path = tmp_path / "pedigree.txt"
    output_path = tmp_path / "A.npy"
    pedigree_path.write_text("1 0 0\n2 0 0\n3 1 2\n", encoding="utf-8")
    monkeypatch.setitem(cli.CONFIG, "enabled", False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_all_matrices.py",
            "build_A",
            "--pedigree",
            str(pedigree_path),
            "--out",
            str(output_path),
        ],
    )

    cli.main()

    np.testing.assert_array_equal(
        np.load(output_path),
        np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.5, 0.5, 1.0]]),
    )
    assert np.load(tmp_path / "A_ids.npy").astype(str).tolist() == ["1", "2", "3"]


def test_build_g_inverse_cli_forwards_backend_and_regularization(monkeypatch):
    captured = {}
    artifact = SimpleNamespace(
        metadata={
            "requested_inverse_method": "woodbury",
            "selection_reason": "explicit_woodbury",
        },
        diagnostics=SimpleNamespace(
            method="woodbury",
            rank=3,
            residual_frobenius=1e-12,
            residual_max=2e-13,
        ),
    )

    def fake_build_g_inverse(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return artifact

    monkeypatch.setattr(cli, "build_g_inverse", fake_build_g_inverse)
    arguments = cli.build_parser().parse_args(
        [
            "build_G_inverse",
            "--bfile",
            "geno",
            "--out",
            "G_inverse.npz",
            "--bending",
            "0.02",
            "--lambda_reg",
            "0.003",
            "--method",
            "woodbury",
            "--block-size",
            "17",
        ]
    )

    cli._dispatch_command(arguments, cli.build_parser())

    assert captured == {
        "args": ("geno",),
        "kwargs": {
            "bending_val": 0.02,
            "block_size": 17,
            "inverse_method": "woodbury",
            "lambda_reg": 0.003,
            "max_residual": 1e-8,
            "output_path": "G_inverse.npz",
        },
    }


@pytest.mark.parametrize("command", ["build_DG", "build_D"])
def test_genomic_dominance_commands_forward_bending(monkeypatch, command):
    matrix = np.eye(2)
    events = []

    def build_d(bfile, **kwargs):
        assert kwargs.pop("_source_provenance") == {}
        events.append(("build", bfile, kwargs))
        return matrix, ["1", "2"]

    monkeypatch.setattr(cli, "build_d_matrix_vitezica", build_d)
    monkeypatch.setattr(
        cli,
        "save_matrix",
        lambda value, ids, path, **kwargs: events.append(
            ("save", value, ids, path, kwargs)
        ),
    )
    args = cli.build_parser().parse_args(
        [
            command,
            "--bfile",
            "geno",
            "--out",
            "DG.npz",
            "--bending",
            "0.025",
        ]
    )

    cli._dispatch_command(args, cli.build_parser())

    assert events[0] == ("build", "geno", {"bending_val": 0.025})
    assert events[1][0] == "save"
    assert events[1][2:] == (
        ["1", "2"],
        "DG.npz",
        {
            "matrix_name": "D_G",
            "metadata": {
                "method": "Vitezica",
                "definition_policy": cli.matrix_definition_policy("D_G"),
                "bending_val": 0.025,
                "block_size": 2048,
                "provenance_status": cli.VERIFIED_PROVENANCE_STATUS,
                "matrix_fingerprint": cli.matrix_fingerprint(
                    matrix,
                    ["1", "2"],
                ),
            },
        },
    )


def test_invert_handler_writes_npz_metadata_and_logs_diagnostics(tmp_path, capsys):
    matrix = np.array([[2.0, 0.5], [0.5, 1.5]])
    ids = ["animal-1", "animal-2"]
    input_path = tmp_path / "G.npz"
    output_path = tmp_path / "G_inverse.npz"
    cli.save_matrix(matrix, ids, str(input_path), matrix_name="G")

    cli._handle_invert(
        argparse.Namespace(
            matrix=str(input_path),
            out=str(output_path),
            matrix_name=None,
            lambda_reg=0.25,
            fallback="raise",
        )
    )

    with np.load(output_path, allow_pickle=False) as archive:
        inverse = archive["matrix"]
        output_ids = archive["ids"].tolist()
        metadata = json.loads(str(archive["metadata"].item()))
    np.testing.assert_allclose(
        inverse,
        np.linalg.inv(matrix + 0.25 * np.eye(2)),
        rtol=1e-14,
    )
    assert output_ids == ids
    assert metadata["matrix_name"] == "G_inverse"
    assert metadata["matrix_kind"] == "G_inverse"
    assert metadata["source"]["matrix_kind"] == "G"
    assert metadata["source"]["metadata"]["matrix_kind"] == "G"
    assert metadata["operation"] == "inverse"
    assert metadata["inverse_method"] == "cholesky"
    assert metadata["rank"] == 2
    assert metadata["lambda_reg"] == 0.25
    assert metadata["fallback"] == "raise"
    assert metadata["fallback_used"] is False
    assert metadata["residual_frobenius"] < 1e-14
    assert metadata["residual_max"] < 1e-14
    output = capsys.readouterr().out
    assert "method=cholesky" in output
    assert "residual_frobenius=" in output
    assert "residual_max=" in output


def test_invert_handler_rejects_npz_matrix_name_conflict(tmp_path):
    input_path = tmp_path / "G.npz"
    cli.save_matrix(np.eye(1), ["a"], str(input_path), matrix_name="G")

    with pytest.raises(ValueError, match="不一致"):
        cli._handle_invert(
            argparse.Namespace(
                matrix=str(input_path),
                out=str(tmp_path / "inverse.npz"),
                matrix_name="A",
                lambda_reg=0.0,
                fallback="raise",
            )
        )


def test_composed_cli_npz_preserves_source_provenance(tmp_path):
    genomic_path = tmp_path / "G.npz"
    epistatic_path = tmp_path / "E.npz"
    cli.save_matrix(
        np.array([[1.0, 0.2], [0.2, 1.1]]),
        ["a", "b"],
        str(genomic_path),
        matrix_name="G",
        metadata={
            "method": "VanRaden1",
            "bending_val": 0.03,
            "block_size": 2048,
        },
    )

    cli._handle_build_e(
        argparse.Namespace(gmatrix=str(genomic_path), out=str(epistatic_path))
    )

    metadata = load_matrix_metadata(str(epistatic_path))
    assert metadata["matrix_kind"] == "E"
    assert metadata["method"] == "Hadamard"
    assert metadata["sources"]["G"]["metadata"]["bending_val"] == 0.03


def test_composed_cli_rejects_npz_with_wrong_matrix_kind(tmp_path):
    additive_path = tmp_path / "A.npz"
    cli.save_matrix(np.eye(1), ["a"], str(additive_path), matrix_name="A")

    with pytest.raises(ValueError, match="不一致"):
        cli._handle_build_e(
            argparse.Namespace(
                gmatrix=str(additive_path),
                out=str(tmp_path / "E.npz"),
            )
        )


def test_cli_rejects_npz_whose_matrix_no_longer_matches_its_fingerprint(tmp_path):
    input_path = tmp_path / "G.npz"
    cli._save_built_matrix(
        np.array([[1.2, 0.1], [0.1, 1.1]]),
        ["a", "b"],
        input_path,
        "G",
        {"method": "VanRaden1"},
    )
    with np.load(input_path, allow_pickle=False) as archive:
        matrix = archive["matrix"].copy()
        ids = archive["ids"].copy()
        metadata = archive["metadata"].copy()
    matrix[0, 0] += 0.1
    with input_path.open("wb") as archive_file:
        np.savez(
            archive_file,
            matrix=matrix,
            ids=ids,
            metadata=metadata,
        )

    with pytest.raises(ValueError, match="matrix_fingerprint.*不一致"):
        cli._handle_build_e(
            argparse.Namespace(
                gmatrix=str(input_path),
                out=str(tmp_path / "E.npz"),
            )
        )
    with pytest.raises(ValueError, match="matrix_fingerprint.*不一致"):
        cli._handle_invert(
            argparse.Namespace(
                matrix=str(input_path),
                out=str(tmp_path / "G_inverse.npz"),
                matrix_name=None,
                lambda_reg=0.0,
                fallback="raise",
            )
        )


@pytest.mark.parametrize("suffix", [".csv", ".npy"])
def test_invert_handler_keeps_legacy_output_formats_writable(tmp_path, suffix):
    matrix = np.array([[2.0, 0.5], [0.5, 1.5]])
    ids = ["1", "2"]
    input_path = tmp_path / "G.npz"
    output_path = tmp_path / f"G_inverse{suffix}"
    cli.save_matrix(matrix, ids, str(input_path), matrix_name="G")

    cli._handle_invert(
        argparse.Namespace(
            matrix=str(input_path),
            out=str(output_path),
            matrix_name="G",
            lambda_reg=0.0,
            fallback="raise",
        )
    )

    inverse, output_ids = load_matrix_with_ids(
        str(output_path),
        matrix_name="G inverse",
    )
    np.testing.assert_allclose(inverse, np.linalg.inv(matrix), rtol=1e-14)
    assert output_ids == ids


def test_run_all_handler_forwards_explicit_legacy_ridge(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        cli, "run_matrix_pipeline", lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setitem(cli.CONFIG, "enabled", False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_all_matrices.py",
            "run_all",
            "--pedigree",
            "ped.txt",
            "--bfile",
            "geno",
            "--out_prefix",
            "matrix",
            "--tau",
            "1.5",
            "--omega",
            "0.75",
            "--bending",
            "0.02",
            "--use_float32",
            "--lambda_reg",
            "0.0001",
        ],
    )

    cli.main()

    assert captured == {
        "pedigree_file": "ped.txt",
        "bfile_prefix": "geno",
        "out_prefix": "matrix",
        "tau": 1.5,
        "omega": 0.75,
        "bending": 0.02,
        "use_float32": True,
        "build_de": True,
        "lambda_reg": 1e-4,
        "output_format": "csv",
        "dg_bending": 0.0,
    }


@pytest.mark.parametrize(
    ("configured_lambda", "expected_lambda"), [(None, 0.0), (1e-4, 1e-4)]
)
def test_config_path_forwards_canonical_default_or_explicit_legacy_ridge(
    monkeypatch, configured_lambda, expected_lambda
):
    captured = {}
    config = {
        "pedigree_file": "ped.txt",
        "plink_prefix": "geno",
        "out_prefix": "matrix",
    }
    if configured_lambda is not None:
        config["lambda_reg"] = configured_lambda
    monkeypatch.setattr(cli, "CONFIG", config)
    monkeypatch.setattr(
        cli, "run_matrix_pipeline", lambda **kwargs: captured.update(kwargs)
    )

    cli.run_from_config()

    assert captured["lambda_reg"] == expected_lambda


def test_build_h_handler_forwards_explicit_lambda(monkeypatch):
    additive = np.eye(2)
    genomic = np.eye(1)
    events = []

    def load_matrix(path, matrix_kind):
        events.append(("load", path, matrix_kind))
        if path == "A.npy":
            return additive, ["1", "2"], {"matrix_kind": matrix_kind}
        return genomic, ["2"], {"matrix_kind": matrix_kind}

    class FakeBuilder:
        def __init__(self, matrix_a, ids_a, matrix_g, ids_g):
            assert matrix_a is additive
            assert ids_a == ["1", "2"]
            assert matrix_g is genomic
            assert ids_g == ["2"]

        def compute(self, **kwargs):
            events.append(("compute", kwargs))
            return additive, ["1", "2"]

    monkeypatch.setattr(cli, "_load_expected_matrix", load_matrix)
    monkeypatch.setattr(cli, "HMatrixBuilder", FakeBuilder)
    monkeypatch.setattr(
        cli,
        "save_matrix",
        lambda matrix, ids, path, **kwargs: events.append(
            ("save", matrix, ids, path, kwargs)
        ),
    )

    cli._handle_build_h(
        argparse.Namespace(
            amatrix="A.npy",
            gmatrix="G.npy",
            out="H.npy",
            tau=1.2,
            omega=0.8,
            use_float32=True,
            lambda_reg=1e-4,
        )
    )

    assert next(event[1] for event in events if event[0] == "compute") == {
        "tau": 1.2,
        "omega": 0.8,
        "use_float32": True,
        "lambda_reg": 1e-4,
    }


def test_build_hd_handler_forwards_explicit_lambda(monkeypatch):
    matrix = np.eye(2)
    captured = {}
    load_results = iter(
        (
            (matrix, ["1", "2"], {"matrix_kind": "D_A"}),
            (matrix, ["1", "2"], {"matrix_kind": "D_G"}),
        )
    )
    monkeypatch.setattr(
        cli, "_load_expected_matrix", lambda *_args, **_kwargs: next(load_results)
    )

    def fake_build_hd(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return matrix, ["1", "2"]

    monkeypatch.setattr(cli, "build_hd_matrix", fake_build_hd)
    monkeypatch.setattr(cli, "save_matrix", lambda *_args, **_kwargs: None)

    cli._handle_build_hd(
        argparse.Namespace(
            damatrix="DA.npy",
            dgmatrix="DG.npy",
            out="HD.npy",
            tau=1.3,
            omega=0.7,
            use_float32=False,
            lambda_reg=1e-4,
        )
    )

    assert captured["kwargs"] == {
        "tau": 1.3,
        "omega": 0.7,
        "use_float32": False,
        "lambda_reg": 1e-4,
    }


def test_run_smart_forwards_explicit_lambda(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        cli, "run_matrix_pipeline", lambda **kwargs: captured.update(kwargs)
    )

    cli._run_smart(
        argparse.Namespace(
            input=["geno.bed"],
            out_prefix="matrix",
            tau=1.4,
            omega=0.6,
            bending=0.02,
            use_float32=False,
            lambda_reg=1e-4,
        )
    )

    assert captured["lambda_reg"] == 1e-4


@pytest.mark.parametrize(
    ("candidate", "expected_pedigree", "expected_prefix"),
    [
        ("geno.BED", None, "geno"),
        ("pedigree.TXT", "pedigree.TXT", None),
    ],
)
def test_run_smart_detects_input_extensions_case_insensitively(
    monkeypatch, candidate, expected_pedigree, expected_prefix
):
    captured = {}
    monkeypatch.setattr(
        cli, "run_matrix_pipeline", lambda **kwargs: captured.update(kwargs)
    )

    cli._run_smart(
        argparse.Namespace(
            input=[candidate],
            out_prefix="matrix",
            tau=1.0,
            omega=1.0,
            bending=0.01,
            use_float32=False,
            lambda_reg=0.0,
        )
    )

    assert captured["pedigree_file"] == expected_pedigree
    assert captured["bfile_prefix"] == expected_prefix
