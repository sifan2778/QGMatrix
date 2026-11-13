"""Tests for the performance architecture: integrity policy and residual modes."""

import numpy as np
import pytest

import qgmatrix.api as matrix_api
from qgmatrix.linalg import (
    _deterministic_column_sample,
    invert_spd,
)
from qgmatrix.provenance import relaxed_integrity_checks


def _write_pedigree(tmp_path):
    pedigree_path = tmp_path / "pedigree.txt"
    pedigree_path.write_text("1 0 0\n2 0 0\n3 1 2\n4 1 2\n5 3 0\n6 3 4\n")
    return str(pedigree_path)


def _spd_matrix(n, seed=7):
    rng = np.random.default_rng(seed)
    root = rng.standard_normal((n, n))
    return root @ root.T + np.eye(n)


def test_relaxed_integrity_context_skips_matrix_rehash_but_keeps_structural_checks(
    tmp_path,
):
    additive = matrix_api.build_a(_write_pedigree(tmp_path))

    # Default policy catches in-place content mutation.
    saved_value = additive.matrix[0, 1]
    additive.matrix[0, 1] += 1.0
    with pytest.raises(ValueError, match="changed after"):
        additive._assert_matrix_integrity()

    # Inside the relaxed context the dense re-hash is skipped by design, so
    # the same in-place mutation is no longer detected.
    with relaxed_integrity_checks():
        additive._assert_matrix_integrity()

    # Metadata mutation is still rejected in relaxed mode (structural check).
    additive.matrix[0, 1] = saved_value
    additive.metadata["unexpected"] = 1
    with pytest.raises(ValueError, match="changed after"):
        additive._assert_matrix_integrity()
    del additive.metadata["unexpected"]
    additive._assert_matrix_integrity()


def test_build_h_relaxed_reverify_flag_matches_default(tmp_path):
    additive = matrix_api.build_a(_write_pedigree(tmp_path))
    genotype_csv = tmp_path / "genotypes.csv"
    genotype_csv.write_text(
        "ID,m1,m2,m3\n3,0,2,1\n4,2,0,1\n5,1,1,0\n6,0,1,2\n",
        encoding="utf-8",
    )
    genomic = matrix_api.build_dg(genotype_csv)
    genomic_tuple = genomic.as_tuple()

    strict = matrix_api.build_h(additive, genomic_tuple, reverify_integrity=True)
    relaxed = matrix_api.build_h(additive, genomic_tuple, reverify_integrity=False)
    np.testing.assert_array_equal(strict.matrix, relaxed.matrix)
    assert strict.ids == relaxed.ids

    with pytest.raises(TypeError):
        matrix_api.build_h(additive, genomic_tuple, reverify_integrity="yes")


def test_residual_check_rejects_unknown_mode():
    with pytest.raises(ValueError, match="residual_check"):
        invert_spd(_spd_matrix(16), residual_check="sometimes")


def test_sampled_residual_estimate_agrees_with_full_sweep():
    matrix = _spd_matrix(600, seed=13)
    full = invert_spd(matrix, residual_check="full")
    sampled = invert_spd(matrix, residual_check="sampled")

    assert full.method == sampled.method == "cholesky"
    np.testing.assert_array_equal(full.inverse, sampled.inverse)
    ratio = sampled.residual_frobenius / full.residual_frobenius
    assert 0.5 < ratio < 2.0
    # The sampled maximum is a lower bound of the exact maximum.
    assert sampled.residual_max <= full.residual_max * (1.0 + 1e-12)


def test_sampled_mode_covers_small_matrices_exactly():
    # Below the sample size the sample is the complete index set.
    sample = _deterministic_column_sample(100)
    assert len(sample) == 100
    matrix = _spd_matrix(100, seed=17)
    full = invert_spd(matrix, residual_check="full")
    sampled = invert_spd(matrix, residual_check="sampled")
    assert sampled.residual_frobenius == pytest.approx(
        full.residual_frobenius, rel=1e-12
    )
    assert sampled.residual_max == pytest.approx(full.residual_max, rel=1e-12)
