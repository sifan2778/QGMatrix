#!/usr/bin/env python3
"""Backward-compatible entry point for :mod:`hpmatrix.linalg`."""

from hpmatrix.linalg import (
    InverseResult,
    cg_solve,
    invert_spd,
    jacobi_precond_from_diag,
    pcg_solve,
    relative_residual,
    residual_metrics,
    run_self_check,
    safe_inv_spd,
    solution_error,
)

__all__ = [
    "InverseResult",
    "invert_spd",
    "safe_inv_spd",
    "cg_solve",
    "pcg_solve",
    "jacobi_precond_from_diag",
    "residual_metrics",
    "relative_residual",
    "solution_error",
    "run_self_check",
]


if __name__ == "__main__":
    run_self_check()
