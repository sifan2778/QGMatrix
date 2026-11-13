import inspect
import sys

import pytest

import build_all_matrices as legacy
import qgmatrix
import qgmatrix.cli as package_cli
from qgmatrix.io import load_matrix_metadata
from qgmatrix.provenance import VERIFIED_PROVENANCE_STATUS

_REQUIRED = "<required>"


def _signature_contract(obj):
    return tuple(
        (
            parameter.name,
            parameter.kind,
            _REQUIRED
            if parameter.default is inspect.Parameter.empty
            else parameter.default,
        )
        for parameter in inspect.signature(obj).parameters.values()
    )


_POSITIONAL = inspect.Parameter.POSITIONAL_OR_KEYWORD
_KEYWORD_ONLY = inspect.Parameter.KEYWORD_ONLY

_EXPECTED_SIGNATURES = {
    "log": (("message", _POSITIONAL, _REQUIRED),),
    "load_pedigree": (("ped_file", _POSITIONAL, _REQUIRED),),
    "renumber_pedigree": (("ped", _POSITIONAL, _REQUIRED),),
    "build_a_matrix_tabular": (("ped", _POSITIONAL, _REQUIRED),),
    "build_d_matrix_from_pedigree": (("pedigree_df", _POSITIONAL, _REQUIRED),),
    "calculate_allele_frequencies": (
        ("bed_reader", _POSITIONAL, _REQUIRED),
        ("block_size", _POSITIONAL, 2048),
    ),
    "build_g_matrix_vanraden": (
        ("bed_file", _POSITIONAL, _REQUIRED),
        ("bending_val", _POSITIONAL, 0.01),
        ("block_size", _POSITIONAL, 2048),
        ("_source_provenance", _KEYWORD_ONLY, None),
        ("_source_capture", _KEYWORD_ONLY, None),
        ("_precomputed_statistics", _KEYWORD_ONLY, None),
    ),
    "build_d_matrix_vitezica": (
        ("bed_file", _POSITIONAL, _REQUIRED),
        ("block_size", _POSITIONAL, 2048),
        ("bending_val", _POSITIONAL, 0.0),
        ("_source_provenance", _KEYWORD_ONLY, None),
        ("_source_capture", _KEYWORD_ONLY, None),
        ("_precomputed_statistics", _KEYWORD_ONLY, None),
    ),
    "build_e_matrix_hadamard": (("G_matrix", _POSITIONAL, _REQUIRED),),
    "HMatrixBuilder": (
        ("A", _POSITIONAL, _REQUIRED),
        ("ids_A", _POSITIONAL, _REQUIRED),
        ("G", _POSITIONAL, _REQUIRED),
        ("ids_G", _POSITIONAL, _REQUIRED),
    ),
    "build_hd_matrix": (
        ("D_A", _POSITIONAL, _REQUIRED),
        ("ids_DA", _POSITIONAL, _REQUIRED),
        ("D_G", _POSITIONAL, _REQUIRED),
        ("ids_DG", _POSITIONAL, _REQUIRED),
        ("tau", _POSITIONAL, 1.0),
        ("omega", _POSITIONAL, 1.0),
        ("use_float32", _POSITIONAL, False),
        ("lambda_reg", _POSITIONAL, 0.0),
    ),
    "load_matrix_with_ids": (
        ("path", _POSITIONAL, _REQUIRED),
        ("matrix_name", _POSITIONAL, "matrix"),
    ),
    "run_matrix_pipeline": (
        ("pedigree_file", _POSITIONAL, None),
        ("bfile_prefix", _POSITIONAL, None),
        ("out_prefix", _POSITIONAL, "output"),
        ("tau", _POSITIONAL, 1.0),
        ("omega", _POSITIONAL, 1.0),
        ("bending", _POSITIONAL, 0.01),
        ("use_float32", _POSITIONAL, False),
        ("build_de", _POSITIONAL, True),
        ("lambda_reg", _POSITIONAL, 0.0),
        ("output_format", _POSITIONAL, "csv"),
        ("dg_bending", _POSITIONAL, 0.0),
    ),
    "run_from_config": (),
    "save_matrix": (
        ("matrix", _POSITIONAL, _REQUIRED),
        ("ids", _POSITIONAL, _REQUIRED),
        ("filename", _POSITIONAL, _REQUIRED),
        ("matrix_name", _KEYWORD_ONLY, "matrix"),
        ("metadata", _KEYWORD_ONLY, None),
    ),
    "main": (),
}


@pytest.mark.parametrize("name", _EXPECTED_SIGNATURES)
def test_legacy_module_reexports_the_package_public_object(name):
    legacy_object = getattr(legacy, name)
    package_object = getattr(qgmatrix, name)

    if name not in {"main", "run_from_config"}:
        assert legacy_object is package_object
    assert inspect.signature(legacy_object) == inspect.signature(package_object)
    assert _signature_contract(package_object) == _EXPECTED_SIGNATURES[name]


def test_legacy_and_package_share_the_same_config_dictionary():
    assert legacy.CONFIG is qgmatrix.CONFIG


def test_legacy_main_honors_rebound_config_and_root_handler(monkeypatch):
    calls = []
    rebound_config = {"enabled": True}
    monkeypatch.setattr(legacy, "CONFIG", rebound_config)
    monkeypatch.setattr(
        legacy, "run_from_config", lambda: calls.append("legacy config")
    )

    legacy.main()

    assert calls == ["legacy config"]
    assert package_cli.CONFIG is not rebound_config


def test_hmatrix_compute_signature_exposes_the_canonical_default():
    expected = (
        ("self", _POSITIONAL, _REQUIRED),
        ("tau", _POSITIONAL, 1.0),
        ("omega", _POSITIONAL, 1.0),
        ("use_float32", _POSITIONAL, False),
        ("lambda_reg", _POSITIONAL, 0.0),
    )
    assert _signature_contract(qgmatrix.HMatrixBuilder.compute) == expected


def test_legacy_cli_keeps_package_verified_npz_writer(monkeypatch, tmp_path):
    pedigree_path = tmp_path / "pedigree.txt"
    output_path = tmp_path / "A.npz"
    pedigree_path.write_text("1 0 0\n2 0 0\n3 1 2\n", encoding="utf-8")
    monkeypatch.setitem(legacy.CONFIG, "enabled", False)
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

    legacy.main()

    metadata = load_matrix_metadata(str(output_path))
    assert metadata["provenance_status"] == VERIFIED_PROVENANCE_STATUS
