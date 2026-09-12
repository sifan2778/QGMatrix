import numpy as np
import pandas as pd
import pytest

import qgmatrix.additive_inverse as additive_inverse
from qgmatrix.linalg import invert_spd
from qgmatrix.pedigree import build_a_matrix_tabular, renumber_pedigree


def _inbred_pedigree() -> pd.DataFrame:
    """Exercise founders, one known parent, two parents, and inbreeding."""

    return pd.DataFrame(
        [
            ("1", "0", "0"),
            ("2", "0", "0"),
            ("3", "1", "2"),
            ("4", "1", "0"),
            ("5", "3", "4"),
            ("6", "3", "5"),
        ],
        columns=["ID", "Sire", "Dam"],
    )


def _generic_inverse(pedigree: pd.DataFrame):
    ordered = renumber_pedigree(pedigree)
    additive, ids = build_a_matrix_tabular(ordered)
    return ordered, additive, ids, invert_spd(additive).inverse


def test_henderson_inverse_matches_generic_cholesky_for_inbred_pedigree():
    pedigree = _inbred_pedigree()
    _, additive, ids, expected = _generic_inverse(pedigree)

    result = additive_inverse.build_a_inverse_from_pedigree(pedigree)

    assert result.ids == ids
    np.testing.assert_allclose(result.inverse, expected, rtol=2e-15, atol=2e-15)
    explicit_residual = additive @ result.inverse - np.eye(len(ids))
    assert result.diagnostics.method == "henderson"
    assert result.diagnostics.rank == len(ids)
    assert result.diagnostics.residual_frobenius == pytest.approx(
        np.linalg.norm(explicit_residual, ord="fro"),
        abs=1e-15,
    )
    assert result.diagnostics.residual_max == pytest.approx(
        np.max(np.abs(explicit_residual)),
        abs=1e-15,
    )
    assert result.diagnostics.mendelian_variance_min == pytest.approx(0.46875)
    assert result.diagnostics.mendelian_variance_max == pytest.approx(1.0)
    assert result.metadata.founder_count == 2
    assert result.metadata.single_known_parent_count == 1
    assert result.metadata.two_known_parent_count == 3
    assert result.metadata.inbred_individual_count == 2


def test_arbitrary_row_order_is_renumbered_and_reported():
    pedigree = _inbred_pedigree().iloc[::-1].reset_index(drop=True)
    ordered, _, ids, expected = _generic_inverse(pedigree)

    result = additive_inverse.build_a_inverse_from_pedigree(pedigree)

    assert result.ids == ordered["ID"].tolist() == ids
    np.testing.assert_allclose(result.inverse, expected, rtol=2e-15, atol=2e-15)
    assert result.metadata.output_order == "renumbered-parent-before-offspring"
    assert result.metadata.input_individual_count == len(pedigree)
    assert result.metadata.completed_parent_count == 0
    assert result.metadata.policy == additive_inverse.HENDERSON_A_INVERSE_POLICY


def test_missing_parent_is_completed_and_included_in_dense_output():
    pedigree = pd.DataFrame(
        [
            ("offspring", "missing-parent", "known-parent"),
            ("known-parent", "0", "0"),
        ],
        columns=["ID", "Sire", "Dam"],
    )
    _, additive, ids, expected = _generic_inverse(pedigree)

    result = additive_inverse.build_a_inverse_from_pedigree(pedigree)

    assert result.ids == ids == ["known-parent", "missing-parent", "offspring"]
    assert result.inverse.shape == (3, 3)
    np.testing.assert_allclose(result.inverse, expected, rtol=2e-15, atol=2e-15)
    np.testing.assert_allclose(
        additive @ result.inverse,
        np.eye(3),
        rtol=2e-15,
        atol=2e-15,
    )
    assert result.metadata.completed_parent_count == 1
    assert result.metadata.individual_count == 3


def test_repeated_parent_columns_follow_the_tabular_matrix_definition():
    pedigree = pd.DataFrame(
        [("parent", "0", "0"), ("clone", "parent", "parent")],
        columns=["ID", "Sire", "Dam"],
    )
    _, additive, _, expected = _generic_inverse(pedigree)

    result = additive_inverse.build_a_inverse_from_pedigree(pedigree)

    np.testing.assert_allclose(result.inverse, expected, rtol=2e-15, atol=2e-15)
    np.testing.assert_allclose(additive @ result.inverse, np.eye(2), atol=2e-15)


def test_direct_constructor_does_not_call_a_generic_inverse(monkeypatch):
    def reject(*_args, **_kwargs):
        raise AssertionError("Henderson construction must not call a dense inverse")

    monkeypatch.setattr(np.linalg, "inv", reject)
    monkeypatch.setattr(np.linalg, "pinv", reject)

    result = additive_inverse.build_a_inverse_from_pedigree(_inbred_pedigree())

    assert result.inverse.shape == (6, 6)
    assert result.diagnostics.residual_max < 1e-14


def test_nonpositive_mendelian_variance_is_rejected(monkeypatch):
    pedigree = pd.DataFrame(
        [("parent", "0", "0"), ("child", "parent", "0")],
        columns=["ID", "Sire", "Dam"],
    )

    def invalid_additive(_ordered):
        # F_parent=3 makes a one-known-parent sampling variance exactly zero.
        return np.diag([4.0, 1.0]), ["parent", "child"]

    monkeypatch.setattr(
        additive_inverse,
        "build_a_matrix_tabular",
        invalid_additive,
    )

    with pytest.raises(ValueError, match="child.*d=0.0"):
        additive_inverse.build_a_inverse_from_pedigree(pedigree)


def test_invalid_input_is_rejected_before_pedigree_processing(monkeypatch):
    def reject(_pedigree):
        raise AssertionError("invalid input must fail before renumbering")

    monkeypatch.setattr(additive_inverse, "renumber_pedigree", reject)

    with pytest.raises(TypeError, match="pedigree_df"):
        additive_inverse.build_a_inverse_from_pedigree([])
