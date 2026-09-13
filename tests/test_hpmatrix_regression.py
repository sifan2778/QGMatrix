#!/usr/bin/env python3
"""Small, deterministic regression tests for HPmatrix core routines."""

import os
import tempfile
import unittest

import numpy as np

from build_all_matrices import HMatrixBuilder, load_pedigree
from matrix_inverse import (
    jacobi_precond_from_diag,
    pcg_solve,
    residual_metrics,
    safe_inv_spd,
)


class TestPedigreeLoader(unittest.TestCase):
    def _load(self, text):
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".ped") as handle:
            handle.write(text)
            path = handle.name
        try:
            return load_pedigree(path)
        finally:
            os.unlink(path)

    def test_header_is_not_an_individual(self):
        ped = self._load("index sir dam\n1 0 0\n2 1 0\n")
        self.assertEqual(ped["ID"].tolist(), ["1", "2"])

    def test_headerless_input_is_preserved(self):
        ped = self._load("1 0 0\n2 1 0\n")
        self.assertEqual(ped["ID"].tolist(), ["1", "2"])

    def test_duplicate_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "重复 ID"):
            self._load("ID Sire Dam\n1 0 0\n1 0 0\n")


class TestNumerics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20260908)
        raw = rng.normal(size=(8, 8))
        self.A = raw @ raw.T + np.eye(8) * 2.0
        self.ids_a = [f"a{i}" for i in range(8)]
        self.ids_g = ["a6", "a2", "a7", "a4"]  # deliberately shuffled
        raw_g = rng.normal(size=(4, 4))
        self.G = raw_g @ raw_g.T + np.eye(4) * 0.5

    def test_regularized_inverse_is_checked_against_regularized_target(self):
        ridge = 1e-4
        inv = safe_inv_spd(self.G, lambda_reg=ridge)
        metrics = residual_metrics(self.G, inv, lambda_reg=ridge)
        self.assertLess(metrics["frobenius"], 1e-10)

    def test_h_and_formula_inverse_are_consistent(self):
        ridge = 1e-4
        H, ids_h = HMatrixBuilder(
            self.A, self.ids_a, self.G, self.ids_g
        ).compute(lambda_reg=ridge)

        common = [item for item in self.ids_a if item in set(self.ids_g)]
        idx_a = [self.ids_a.index(item) for item in common]
        idx_g = [self.ids_g.index(item) for item in common]
        A22 = self.A[np.ix_(idx_a, idx_a)]
        G22 = self.G[np.ix_(idx_g, idx_g)]

        A_inv = safe_inv_spd(self.A, lambda_reg=0.0)
        A22_inv = safe_inv_spd(A22, lambda_reg=0.0)
        G22_inv = safe_inv_spd(G22, lambda_reg=ridge)
        H_inv_formula = A_inv.copy()
        H_inv_formula[np.ix_(idx_a, idx_a)] += G22_inv - A22_inv

        residual = np.linalg.norm(H @ H_inv_formula - np.eye(len(ids_h)), "fro")
        direct = safe_inv_spd(H, lambda_reg=0.0)
        relative_difference = (
            np.linalg.norm(H_inv_formula - direct, "fro")
            / np.linalg.norm(direct, "fro")
        )
        self.assertLess(residual, 1e-9)
        self.assertLess(relative_difference, 1e-10)

    def test_pcg_reports_nonconvergence(self):
        b = np.arange(1.0, 9.0)
        precond = jacobi_precond_from_diag(np.diag(self.A))
        with self.assertRaisesRegex(RuntimeError, "未收敛"):
            pcg_solve(
                lambda x: self.A @ x,
                b,
                precond,
                tol=1e-14,
                max_iter=1,
                raise_on_nonconvergence=True,
            )

    def test_pcg_converges_and_uses_true_residual(self):
        b = np.arange(1.0, 9.0)
        precond = jacobi_precond_from_diag(np.diag(self.A))
        x, iterations, relres = pcg_solve(
            lambda value: self.A @ value,
            b,
            precond,
            tol=1e-11,
            max_iter=100,
            raise_on_nonconvergence=True,
        )
        reference = np.linalg.solve(self.A, b)
        self.assertLess(iterations, 100)
        self.assertLess(relres, 1e-11)
        self.assertTrue(np.allclose(x, reference, rtol=1e-9, atol=1e-10))


if __name__ == "__main__":
    unittest.main(verbosity=2)
