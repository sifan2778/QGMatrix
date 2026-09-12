"""Public Python API for Quantitative Genetics Matrix Toolkit.

The public objects are loaded lazily so importing a focused submodule does not
pull in unrelated optional or heavy dependencies. In particular, the legacy
``matrix_inverse`` entry point remains usable with only NumPy and SciPy.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "PRODUCT_NAME": ("._branding", "PRODUCT_NAME"),
    "AUTO_DA_INVERSE_POLICY": (
        ".pedigree_inverse",
        "AUTO_DA_INVERSE_POLICY",
    ),
    "HENDERSON_A_INVERSE_POLICY": (
        ".additive_inverse",
        "HENDERSON_A_INVERSE_POLICY",
    ),
    "AUTO_DG_INVERSE_POLICY": (
        ".dominance_inverse",
        "AUTO_DG_INVERSE_POLICY",
    ),
    "AUTO_DG_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO": (
        ".dominance_inverse",
        "AUTO_DG_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO",
    ),
    "AUTO_FULL_SIB_MIN_INDIVIDUAL_TO_CLASS_RATIO": (
        ".pedigree_inverse",
        "AUTO_FULL_SIB_MIN_INDIVIDUAL_TO_CLASS_RATIO",
    ),
    "AUTO_G_INVERSE_POLICY": (".genomic_inverse", "AUTO_G_INVERSE_POLICY"),
    "AUTO_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO": (
        ".genomic_inverse",
        "AUTO_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO",
    ),
    "DEFAULT_MAX_INVERSE_RESIDUAL": (
        ".linalg",
        "DEFAULT_MAX_INVERSE_RESIDUAL",
    ),
    "CONFIG": (".cli", "CONFIG"),
    "HMatrixBuilder": (".single_step", "HMatrixBuilder"),
    "InverseMethod": (".linalg", "InverseMethod"),
    "InverseResult": (".linalg", "InverseResult"),
    "PedigreeAdditiveInverseDiagnostics": (
        ".additive_inverse",
        "PedigreeAdditiveInverseDiagnostics",
    ),
    "PedigreeAdditiveInverseMetadata": (
        ".additive_inverse",
        "PedigreeAdditiveInverseMetadata",
    ),
    "PedigreeAdditiveInverseResult": (
        ".additive_inverse",
        "PedigreeAdditiveInverseResult",
    ),
    "PedigreeDominanceInverseResult": (
        ".pedigree_inverse",
        "PedigreeDominanceInverseResult",
    ),
    "GInverseSelection": (".genomic_inverse", "GInverseSelection"),
    "GenomicInverseResult": (".genomic_inverse", "GenomicInverseResult"),
    "DGInverseSelection": (".dominance_inverse", "DGInverseSelection"),
    "DAInversePartition": (".pedigree_inverse", "DAInversePartition"),
    "DAInverseSelection": (".pedigree_inverse", "DAInverseSelection"),
    "GenomicDominanceInverseResult": (
        ".dominance_inverse",
        "GenomicDominanceInverseResult",
    ),
    "ComponentInverseDiagnostics": (
        ".single_step_inverse",
        "ComponentInverseDiagnostics",
    ),
    "SingleStepInverseDiagnostics": (
        ".single_step_inverse",
        "SingleStepInverseDiagnostics",
    ),
    "SingleStepInverseResult": (
        ".single_step_inverse",
        "SingleStepInverseResult",
    ),
    "RelationshipMatrix": (".api", "RelationshipMatrix"),
    "build_a": (".api", "build_a"),
    "build_a_inverse": (".api", "build_a_inverse"),
    "build_a_inverse_from_pedigree": (
        ".additive_inverse",
        "build_a_inverse_from_pedigree",
    ),
    "build_a_matrix_tabular": (".pedigree", "build_a_matrix_tabular"),
    "build_da": (".api", "build_da"),
    "build_da_inverse": (".api", "build_da_inverse"),
    "build_da_inverse_from_pedigree": (
        ".pedigree_inverse",
        "build_da_inverse_from_pedigree",
    ),
    "build_dg": (".api", "build_dg"),
    "build_dg_inverse": (".api", "build_dg_inverse"),
    "build_dg_inverse_vitezica": (
        ".dominance_inverse",
        "build_dg_inverse_vitezica",
    ),
    "build_d_matrix_from_pedigree": (".pedigree", "build_d_matrix_from_pedigree"),
    "build_d_matrix_vitezica": (".genomic", "build_d_matrix_vitezica"),
    "build_e": (".api", "build_e"),
    "build_e_matrix_hadamard": (".genomic", "build_e_matrix_hadamard"),
    "build_g": (".api", "build_g"),
    "build_g_inverse": (".api", "build_g_inverse"),
    "build_g_inverse_vanraden": (
        ".genomic_inverse",
        "build_g_inverse_vanraden",
    ),
    "build_g_matrix_vanraden": (".genomic", "build_g_matrix_vanraden"),
    "build_h": (".api", "build_h"),
    "build_h_inverse": (".api", "build_h_inverse"),
    "build_hd": (".api", "build_hd"),
    "build_hd_inverse": (".api", "build_hd_inverse"),
    "build_hd_matrix": (".single_step", "build_hd_matrix"),
    "build_single_step_inverse": (
        ".single_step_inverse",
        "build_single_step_inverse",
    ),
    "assemble_single_step_inverse": (
        ".single_step_inverse",
        "assemble_single_step_inverse",
    ),
    "build_parser": (".cli", "build_parser"),
    "calculate_allele_frequencies": (".genomic", "calculate_allele_frequencies"),
    "cg_solve": (".linalg", "cg_solve"),
    "jacobi_precond_from_diag": (".linalg", "jacobi_precond_from_diag"),
    "invert_spd": (".linalg", "invert_spd"),
    "invert_matrix": (".api", "invert_matrix"),
    "load_matrix_metadata": (".io", "load_matrix_metadata"),
    "load_matrix_with_ids": (".io", "load_matrix_with_ids"),
    "load_relationship_matrix": (".api", "load_relationship_matrix"),
    "load_pedigree": (".pedigree", "load_pedigree"),
    "log": ("._logging", "log"),
    "main": (".cli", "main"),
    "pcg_solve": (".linalg", "pcg_solve"),
    "relative_residual": (".linalg", "relative_residual"),
    "renumber_pedigree": (".pedigree", "renumber_pedigree"),
    "residual_metrics": (".linalg", "residual_metrics"),
    "run_from_config": (".cli", "run_from_config"),
    "run_matrix_pipeline": (".pipeline", "run_matrix_pipeline"),
    "run_self_check": (".linalg", "run_self_check"),
    "safe_inv_spd": (".linalg", "safe_inv_spd"),
    "select_g_inverse_method": (
        ".genomic_inverse",
        "select_g_inverse_method",
    ),
    "select_dg_inverse_method": (
        ".dominance_inverse",
        "select_dg_inverse_method",
    ),
    "select_da_inverse_method": (
        ".pedigree_inverse",
        "select_da_inverse_method",
    ),
    "save_matrix": (".io", "save_matrix"),
    "solution_error": (".linalg", "solution_error"),
    "normalize_ids": (".validation", "normalize_ids"),
    "validate_relationship_matrix": (
        ".validation",
        "validate_relationship_matrix",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Resolve one public export only when callers first request it."""

    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(import_module(module_name, __name__), attribute_name)
    # CONFIG is intentionally not cached: if advanced callers replace the
    # canonical object in qgmatrix.cli, package-level access follows it.
    if name != "CONFIG":
        globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy public exports in interactive discovery."""

    return sorted(set(globals()) | set(__all__))
