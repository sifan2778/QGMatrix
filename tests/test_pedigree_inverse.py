import numpy as np
import pandas as pd
import pytest

import hpmatrix.pedigree_inverse as pedigree_inverse
from hpmatrix.linalg import invert_spd
from hpmatrix.pedigree import build_d_matrix_from_pedigree


def _compressed_pedigree() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("1", "0", "0"),
            ("2", "0", "0"),
            ("3", "1", "2"),
            ("4", "2", "1"),
            ("5", "3", "4"),
            ("6", "4", "3"),
        ],
        columns=["ID", "Sire", "Dam"],
    )


def _direct_result(pedigree, lambda_reg=0.0, fallback="raise"):
    dominance, ids = build_d_matrix_from_pedigree(pedigree)
    return invert_spd(
        dominance,
        lambda_reg=lambda_reg,
        fallback=fallback,
    ), ids


@pytest.mark.parametrize("lambda_reg", [0.0, 0.125, 2.0])
def test_full_sib_compression_matches_generic_dense_inverse(lambda_reg):
    pedigree = _compressed_pedigree()
    expected, ids = _direct_result(pedigree, lambda_reg)

    result = pedigree_inverse.build_da_inverse_from_pedigree(
        pedigree,
        inverse_method="full_sib",
        lambda_reg=lambda_reg,
    )

    assert result.ids == ids
    np.testing.assert_allclose(result.inverse, expected.inverse, rtol=3e-15, atol=3e-15)
    assert result.diagnostics.inverse is result.inverse
    assert result.diagnostics.method == "cholesky"
    assert result.diagnostics.rank == len(ids)
    assert result.diagnostics.lambda_reg == pytest.approx(lambda_reg)
    assert result.diagnostics.residual_frobenius < 2e-14
    assert result.diagnostics.residual_max < 1e-14
    assert result.selection.selected_method == "full_sib"
    assert result.full_sib_class_count == 2
    assert result.isolated_count == 2
    assert result.partition.parent_pairs == (("1", "2"), ("3", "4"))
    assert result.partition.member_indices == ((2, 3), (4, 5))
    assert result.partition.member_ids == (("3", "4"), ("5", "6"))
    assert result.partition.isolated_indices == (0, 1)
    assert result.partition.isolated_ids == ("1", "2")


def test_parent_order_is_ignored_when_forming_full_sib_classes():
    result = pedigree_inverse.build_da_inverse_from_pedigree(
        _compressed_pedigree(),
        inverse_method="full_sib",
    )

    assert result.full_sib_class_count == 2
    assert result.partition.member_indices == ((2, 3), (4, 5))


def test_cross_class_relationships_are_expanded_exactly():
    pedigree = _compressed_pedigree()
    dominance, _ = build_d_matrix_from_pedigree(pedigree)
    assert dominance[2, 4] != 0.0

    result = pedigree_inverse.build_da_inverse_from_pedigree(
        pedigree,
        inverse_method="full_sib",
    )

    np.testing.assert_allclose(result.inverse, np.linalg.inv(dominance), atol=3e-15)
    assert result.inverse[2, 4] != 0.0
    assert result.inverse[3, 5] == pytest.approx(result.inverse[2, 4])


def test_singleton_classes_have_no_spurious_contrast_requirement():
    pedigree = pd.DataFrame(
        [
            ("1", "0", "0"),
            ("2", "0", "0"),
            ("3", "1", "2"),
            ("4", "1", "3"),
        ],
        columns=["ID", "Sire", "Dam"],
    )
    expected, _ = _direct_result(pedigree, lambda_reg=0.05)

    result = pedigree_inverse.build_da_inverse_from_pedigree(
        pedigree,
        inverse_method="full_sib",
        lambda_reg=0.05,
    )

    assert result.partition.member_indices == ((2,), (3,))
    np.testing.assert_allclose(result.inverse, expected.inverse, atol=3e-15)


def test_compressed_path_does_not_materialize_dominance_matrix(monkeypatch):
    def reject(*_args, **_kwargs):
        raise AssertionError("full-sib path must not materialize D_A")

    monkeypatch.setattr(pedigree_inverse, "build_d_matrix_from_pedigree", reject)

    result = pedigree_inverse.build_da_inverse_from_pedigree(
        _compressed_pedigree(),
        inverse_method="full_sib",
    )

    assert result.selection.selected_method == "full_sib"
    assert np.isfinite(result.inverse).all()


def test_no_full_parent_classes_are_solved_analytically(monkeypatch):
    pedigree = pd.DataFrame(
        [("1", "0", "0"), ("2", "1", "0"), ("3", "0", "2")],
        columns=["ID", "Sire", "Dam"],
    )

    def reject(*_args, **_kwargs):
        raise AssertionError("diagonal D_A must not build A, D_A, or factorize")

    monkeypatch.setattr(pedigree_inverse, "build_a_matrix_tabular", reject)
    monkeypatch.setattr(pedigree_inverse, "build_d_matrix_from_pedigree", reject)
    monkeypatch.setattr(pedigree_inverse, "invert_spd", reject)

    result = pedigree_inverse.build_da_inverse_from_pedigree(
        pedigree,
        inverse_method="auto",
        lambda_reg=0.25,
        fallback="pinv",
    )

    np.testing.assert_array_equal(result.inverse, np.eye(3) / 1.25)
    assert result.selection.selected_method == "full_sib"
    assert "diagonal_analytical" in result.selection.reason
    assert result.full_sib_class_count == 0
    assert result.isolated_count == 3
    assert result.diagnostics.method == "cholesky"
    assert result.diagnostics.fallback == "pinv"
    assert result.diagnostics.fallback_used is False
    assert result.diagnostics.rank == 3
    assert result.diagnostics.residual_frobenius == 0.0


@pytest.mark.parametrize(
    ("individuals", "classes", "expected", "reason"),
    [
        (5, 2, "full_sib", "below_half"),
        (4, 2, "cholesky", "at_or_above_half"),
        (3, 2, "cholesky", "at_or_above_half"),
        (5, 0, "full_sib", "diagonal_analytical"),
    ],
)
def test_auto_policy_has_an_exact_two_to_one_boundary(
    individuals, classes, expected, reason
):
    selection = pedigree_inverse.select_da_inverse_method(
        individuals,
        classes,
        inverse_method="auto",
    )

    assert selection.requested_method == "auto"
    assert selection.selected_method == expected
    assert reason in selection.reason
    assert selection.policy == "full-sib-compression-2k-lt-n-v1"


def test_auto_integration_uses_compression_below_and_dense_at_boundary(monkeypatch):
    below = _compressed_pedigree()  # n=6, k=2
    boundary = pd.DataFrame(  # n=4, k=2
        [
            ("1", "0", "0"),
            ("2", "0", "0"),
            ("3", "1", "2"),
            ("4", "1", "3"),
        ],
        columns=["ID", "Sire", "Dam"],
    )
    calls = []
    original = pedigree_inverse.build_d_matrix_from_pedigree

    def record(pedigree):
        calls.append(len(pedigree))
        return original(pedigree)

    monkeypatch.setattr(pedigree_inverse, "build_d_matrix_from_pedigree", record)
    compressed = pedigree_inverse.build_da_inverse_from_pedigree(below)
    dense = pedigree_inverse.build_da_inverse_from_pedigree(boundary)

    assert compressed.selection.selected_method == "full_sib"
    assert dense.selection.selected_method == "cholesky"
    assert calls == [4]


def test_explicit_backend_overrides_auto_dimension_policy():
    compressed = pedigree_inverse.select_da_inverse_method(
        4, 2, inverse_method="full_sib"
    )
    dense = pedigree_inverse.select_da_inverse_method(100, 1, inverse_method="cholesky")

    assert compressed.selected_method == "full_sib"
    assert compressed.reason == "explicit_full_sib"
    assert dense.selected_method == "cholesky"
    assert dense.reason == "explicit_cholesky"


def test_dense_backend_respects_explicit_pinv_fallback(monkeypatch):
    pedigree = pd.DataFrame(
        [("1", "0", "0"), ("2", "0", "0")],
        columns=["ID", "Sire", "Dam"],
    )
    singular = np.ones((2, 2), dtype=np.float64)

    def build(_pedigree):
        return singular.copy(), ["1", "2"]

    monkeypatch.setattr(pedigree_inverse, "build_d_matrix_from_pedigree", build)

    with pytest.raises(np.linalg.LinAlgError, match="fallback='pinv'"):
        pedigree_inverse.build_da_inverse_from_pedigree(
            pedigree,
            inverse_method="cholesky",
        )

    result = pedigree_inverse.build_da_inverse_from_pedigree(
        pedigree,
        inverse_method="cholesky",
        fallback="pinv",
    )

    np.testing.assert_allclose(result.inverse, np.linalg.pinv(singular), atol=2e-15)
    assert result.diagnostics.method == "pinv"
    assert result.diagnostics.fallback_used is True
    assert result.diagnostics.rank == 1


def test_compressed_spd_failure_uses_full_dense_fallback(monkeypatch):
    pedigree = _compressed_pedigree()
    original_relationships = pedigree_inverse._class_relationships
    original_builder = pedigree_inverse.build_d_matrix_from_pedigree
    dense_calls = []

    def invalid_contrast(*args, **kwargs):
        relationships = original_relationships(*args, **kwargs)
        relationships[0, 0] = 2.0
        return relationships

    def record_dense(value):
        dense_calls.append(True)
        return original_builder(value)

    monkeypatch.setattr(pedigree_inverse, "_class_relationships", invalid_contrast)
    monkeypatch.setattr(
        pedigree_inverse,
        "build_d_matrix_from_pedigree",
        record_dense,
    )

    with pytest.raises(np.linalg.LinAlgError, match="contrast eigenvalue"):
        pedigree_inverse.build_da_inverse_from_pedigree(
            pedigree,
            inverse_method="full_sib",
        )
    result = pedigree_inverse.build_da_inverse_from_pedigree(
        pedigree,
        inverse_method="full_sib",
        fallback="pinv",
    )

    expected, _ = _direct_result(pedigree, fallback="pinv")
    np.testing.assert_allclose(result.inverse, expected.inverse, atol=3e-15)
    assert dense_calls == [True]
    assert result.selection.selected_method == "cholesky"
    assert result.selection.reason == "full_sib_spd_failure_used_dense_fallback"


@pytest.mark.parametrize(
    ("args", "error", "message"),
    [
        ((0, 0), ValueError, "individual_count"),
        ((True, 0), TypeError, "individual_count"),
        ((4, -1), ValueError, "full_sib_class_count"),
        ((4, True), TypeError, "full_sib_class_count"),
        ((4, 5), ValueError, "cannot exceed"),
    ],
)
def test_selector_rejects_invalid_dimensions(args, error, message):
    with pytest.raises(error, match=message):
        pedigree_inverse.select_da_inverse_method(*args)


@pytest.mark.parametrize("method", ["bad", 1, None])
def test_selector_and_builder_reject_invalid_method(method):
    with pytest.raises((TypeError, ValueError), match="inverse_method"):
        pedigree_inverse.select_da_inverse_method(4, 1, inverse_method=method)
    with pytest.raises((TypeError, ValueError), match="inverse_method"):
        pedigree_inverse.build_da_inverse_from_pedigree(
            _compressed_pedigree(), inverse_method=method
        )


@pytest.mark.parametrize(
    ("option", "value", "error"),
    [
        ("lambda_reg", -1.0, ValueError),
        ("lambda_reg", np.inf, ValueError),
        ("lambda_reg", np.nan, ValueError),
        ("lambda_reg", True, TypeError),
        ("lambda_reg", "0.1", TypeError),
        ("symmetry_tol", -1.0, ValueError),
        ("symmetry_tol", np.inf, ValueError),
        ("symmetry_tol", True, TypeError),
        ("fallback", "automatic", ValueError),
        ("fallback", None, TypeError),
    ],
)
def test_invalid_options_are_rejected(option, value, error):
    with pytest.raises(error, match=option):
        pedigree_inverse.build_da_inverse_from_pedigree(
            _compressed_pedigree(),
            **{option: value},
        )


def test_builder_requires_a_dataframe():
    with pytest.raises(TypeError, match="pedigree_df"):
        pedigree_inverse.build_da_inverse_from_pedigree([])
