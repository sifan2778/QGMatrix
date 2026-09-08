"""Public Python API for HPmatrix.

The public objects are loaded lazily so importing a focused submodule does not
pull in unrelated optional or heavy dependencies. In particular, the legacy
``matrix_inverse`` entry point remains usable with only NumPy and SciPy.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AUTO_G_INVERSE_POLICY": (".genomic_inverse", "AUTO_G_INVERSE_POLICY"),
    "AUTO_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO": (
        ".genomic_inverse",
        "AUTO_WOODBURY_MIN_INDIVIDUAL_TO_MARKER_RATIO",
    ),
    "CONFIG": (".cli", "CONFIG"),
    "HMatrixBuilder": (".single_step", "HMatrixBuilder"),
    "InverseMethod": (".linalg", "InverseMethod"),
    "InverseResult": (".linalg", "InverseResult"),
    "GInverseSelection": (".genomic_inverse", "GInverseSelection"),
    "GenomicInverseResult": (".genomic_inverse", "GenomicInverseResult"),
    "RelationshipMatrix": (".api", "RelationshipMatrix"),
    "build_a": (".api", "build_a"),
    "build_a_matrix_tabular": (".pedigree", "build_a_matrix_tabular"),
    "build_da": (".api", "build_da"),
    "build_dg": (".api", "build_dg"),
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
    "build_hd": (".api", "build_hd"),
    "build_hd_matrix": (".single_step", "build_hd_matrix"),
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
    # canonical object in hpmatrix.cli, package-level access follows it.
    if name != "CONFIG":
        globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy public exports in interactive discovery."""

    return sorted(set(globals()) | set(__all__))
