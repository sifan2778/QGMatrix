#!/usr/bin/env python3
"""Build and check small pedigree matrices without external data."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_all_matrices import (
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    load_pedigree,
    renumber_pedigree,
    save_matrix,
)
from matrix_inverse import residual_metrics, safe_inv_spd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
ped = renumber_pedigree(load_pedigree(HERE / "pedigree.txt"))
A, ids_a = build_a_matrix_tabular(ped)
D_A, ids_da = build_d_matrix_from_pedigree(ped)
save_matrix(A, ids_a, str(OUT / "A.npy"))
save_matrix(D_A, ids_da, str(OUT / "DA.npy"))
A_inv = safe_inv_spd(A, lambda_reg=0.0)
metrics = residual_metrics(A, A_inv, lambda_reg=0.0)
assert ids_a == ids_da == ["1", "2", "3", "4"]
assert np.allclose(A, A.T)
assert metrics["frobenius"] < 1e-10
print(f"A shape={A.shape}; inverse residual={metrics['frobenius']:.3e}")
print(f"outputs={OUT}")
