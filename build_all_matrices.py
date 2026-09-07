#!/usr/bin/env python3
"""Source-compatible API and CLI shim for :mod:`hpmatrix`.

Existing imports and ``python build_all_matrices.py ...`` commands continue to
work while the implementation is maintained in focused package modules.  The
scientifically incorrect historical H/H_D default is intentionally migrated;
pass ``lambda_reg=1e-4`` to reproduce that result.
"""

from __future__ import annotations

import hpmatrix.cli as _package_cli
from hpmatrix import (
    CONFIG,
    HMatrixBuilder,
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    build_d_matrix_vitezica,
    build_e_matrix_hadamard,
    build_g_matrix_vanraden,
    build_hd_matrix,
    calculate_allele_frequencies,
    load_matrix_with_ids,
    load_pedigree,
    log,
    renumber_pedigree,
    run_matrix_pipeline,
    save_matrix,
)
from hpmatrix import main as _package_main
from hpmatrix import run_from_config as _package_run_from_config

_CLI_DEPENDENCIES = (
    "CONFIG",
    "HMatrixBuilder",
    "build_a_matrix_tabular",
    "build_d_matrix_from_pedigree",
    "build_d_matrix_vitezica",
    "build_e_matrix_hadamard",
    "build_g_matrix_vanraden",
    "build_hd_matrix",
    "load_matrix_with_ids",
    "load_pedigree",
    "log",
    "renumber_pedigree",
    "run_from_config",
    "run_matrix_pipeline",
    "save_matrix",
)


def _call_package_cli(entrypoint):
    """Run the package CLI with this legacy module's current global bindings."""

    replacements = {name: globals()[name] for name in _CLI_DEPENDENCIES}
    previous = {name: getattr(_package_cli, name) for name in replacements}
    try:
        for name, value in replacements.items():
            setattr(_package_cli, name, value)
        return entrypoint()
    finally:
        for name, value in previous.items():
            setattr(_package_cli, name, value)


def run_from_config() -> None:
    """Run using the legacy module's current ``CONFIG`` binding."""

    return _call_package_cli(_package_run_from_config)


def main() -> None:
    """Dispatch while preserving legacy global rebinding and monkeypatching."""

    return _call_package_cli(_package_main)


__all__ = [
    "CONFIG",
    "log",
    "load_pedigree",
    "renumber_pedigree",
    "build_a_matrix_tabular",
    "build_d_matrix_from_pedigree",
    "calculate_allele_frequencies",
    "build_g_matrix_vanraden",
    "build_d_matrix_vitezica",
    "build_e_matrix_hadamard",
    "HMatrixBuilder",
    "build_hd_matrix",
    "load_matrix_with_ids",
    "run_matrix_pipeline",
    "run_from_config",
    "save_matrix",
    "main",
]


if __name__ == "__main__":
    main()
