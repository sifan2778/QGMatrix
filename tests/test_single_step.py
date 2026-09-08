import numpy as np
import pytest

import hpmatrix.single_step as single_step
from hpmatrix.single_step import HMatrixBuilder, build_hd_matrix

PEDIGREE_IDS = ["1", "2", "3", "4"]
ADDITIVE = np.array(
    [
        [1.0, 0.0, 0.5, 0.5],
        [0.0, 1.0, 0.5, 0.5],
        [0.5, 0.5, 1.0, 0.5],
        [0.5, 0.5, 0.5, 1.0],
    ],
    dtype=np.float64,
)
GENOMIC_IDS = ["3", "4"]
GENOMIC = np.array([[1.2, 0.3], [0.3, 0.9]], dtype=np.float64)
EXPECTED_UNREGULARIZED_H = np.array(
    [
        [29 / 30, -1 / 30, 0.5, 0.4],
        [-1 / 30, 29 / 30, 0.5, 0.4],
        [0.5, 0.5, 1.2, 0.3],
        [0.4, 0.4, 0.3, 0.9],
    ],
    dtype=np.float64,
)
EXPECTED_LEGACY_REGULARIZED_H = np.array(
    [
        [
            0.9666933299262618,
            -0.03330667007373824,
            0.5000333311112594,
            0.40003999733351114,
        ],
        [
            -0.03330667007373824,
            0.9666933299262618,
            0.5000333311112594,
            0.40003999733351114,
        ],
        [
            0.5000333311112594,
            0.5000333311112594,
            1.2001000000000002,
            0.30000000000000004,
        ],
        [
            0.40003999733351114,
            0.40003999733351114,
            0.30000000000000004,
            0.9001000000000001,
        ],
    ],
    dtype=np.float64,
)


@pytest.mark.parametrize("genomic_order", [(0, 1), (1, 0)])
def test_h_lambda_zero_matches_golden_with_reordered_genomic_ids(genomic_order):
    order = list(genomic_order)
    genomic = GENOMIC[np.ix_(order, order)]
    genomic_ids = [GENOMIC_IDS[index] for index in order]

    observed, ids = HMatrixBuilder(
        ADDITIVE, PEDIGREE_IDS, genomic, genomic_ids
    ).compute(lambda_reg=0.0)

    assert ids == PEDIGREE_IDS
    np.testing.assert_allclose(
        observed,
        EXPECTED_UNREGULARIZED_H,
        rtol=1e-13,
        atol=1e-13,
    )


def test_build_hd_uses_the_same_unregularized_block_formula():
    observed, ids = build_hd_matrix(
        ADDITIVE,
        PEDIGREE_IDS,
        GENOMIC,
        GENOMIC_IDS,
    )

    assert ids == PEDIGREE_IDS
    np.testing.assert_allclose(
        observed,
        EXPECTED_UNREGULARIZED_H,
        rtol=1e-13,
        atol=1e-13,
    )


def test_h_rejects_inputs_without_common_ids():
    with pytest.raises(ValueError, match="必须全部存在于 A"):
        HMatrixBuilder(
            ADDITIVE,
            PEDIGREE_IDS,
            np.eye(2),
            ["unrelated-1", "unrelated-2"],
        ).compute(lambda_reg=0.0)


def test_h_rejects_genomic_ids_only_partly_present_in_pedigree():
    with pytest.raises(ValueError, match="not-in-pedigree"):
        HMatrixBuilder(
            ADDITIVE,
            PEDIGREE_IDS,
            np.eye(2),
            ["3", "not-in-pedigree"],
        ).compute()


def test_h_accepts_integer_ids_equivalently_to_string_ids():
    observed, ids = HMatrixBuilder(
        ADDITIVE,
        [1, 2, 3, 4],
        GENOMIC,
        [3, 4],
    ).compute(lambda_reg=0.0)

    np.testing.assert_allclose(
        observed,
        EXPECTED_UNREGULARIZED_H,
        rtol=1e-13,
        atol=1e-13,
    )
    assert ids == PEDIGREE_IDS


def test_h_promotes_integer_matrices_before_applying_float_corrections():
    observed, ids = HMatrixBuilder(
        np.eye(3, dtype=np.int64),
        [1, 2, 3],
        np.eye(2, dtype=np.int64),
        [2, 3],
    ).compute()

    assert observed.dtype == np.float64
    assert ids == ["1", "2", "3"]
    np.testing.assert_array_equal(observed, np.eye(3))


def test_float32_compute_does_not_mutate_builder_precision():
    builder = HMatrixBuilder(ADDITIVE, PEDIGREE_IDS, GENOMIC, GENOMIC_IDS)

    reduced_precision, _ = builder.compute(use_float32=True)
    full_precision, _ = builder.compute(use_float32=False)

    assert reduced_precision.dtype == np.float32
    assert full_precision.dtype == np.float64
    assert builder.A.dtype == np.float64
    assert builder.G.dtype == np.float64
    np.testing.assert_allclose(
        full_precision,
        EXPECTED_UNREGULARIZED_H,
        rtol=1e-13,
        atol=1e-13,
    )


def test_float32_source_is_not_round_tripped_through_float64_for_float32_compute():
    builder = HMatrixBuilder(
        ADDITIVE.astype(np.float32),
        PEDIGREE_IDS,
        GENOMIC.astype(np.float32),
        GENOMIC_IDS,
    )

    reduced_precision, _ = builder.compute(use_float32=True)
    full_precision, _ = builder.compute(use_float32=False)

    assert builder.A.dtype == np.float32
    assert builder.G.dtype == np.float32
    assert reduced_precision.dtype == np.float32
    assert full_precision.dtype == np.float64


@pytest.mark.parametrize(
    ("matrix", "ids", "message"),
    [
        (np.ones((2, 3)), ["a", "b"], "方阵"),
        (np.eye(2), ["a"], "ID 数量"),
        (np.array([[1.0, 0.1], [0.0, 1.0]]), ["a", "b"], "不对称"),
        (np.array([[1.0, np.nan], [np.nan, 1.0]]), ["a", "b"], "NaN"),
    ],
)
def test_h_rejects_invalid_a_matrix(matrix, ids, message):
    with pytest.raises(ValueError, match=message):
        HMatrixBuilder(matrix, ids, GENOMIC, GENOMIC_IDS)


def test_h_rejects_ids_that_collide_after_string_normalization():
    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        HMatrixBuilder(np.eye(2), [1, "1"], GENOMIC, GENOMIC_IDS)


def test_default_matches_the_unregularized_h_definition():
    observed, _ = HMatrixBuilder(ADDITIVE, PEDIGREE_IDS, GENOMIC, GENOMIC_IDS).compute()

    np.testing.assert_allclose(
        observed,
        EXPECTED_UNREGULARIZED_H,
        rtol=1e-13,
        atol=1e-13,
    )


def test_explicit_legacy_regularization_reproduces_previous_default():
    observed, _ = HMatrixBuilder(ADDITIVE, PEDIGREE_IDS, GENOMIC, GENOMIC_IDS).compute(
        lambda_reg=1e-4
    )

    np.testing.assert_allclose(
        observed,
        EXPECTED_LEGACY_REGULARIZED_H,
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize(
    ("keyword", "value", "exception"),
    [
        ("tau", np.nan, ValueError),
        ("omega", np.inf, ValueError),
        ("lambda_reg", -1e-4, ValueError),
        ("lambda_reg", "ridge", TypeError),
        ("tau", 1 + 0j, TypeError),
        ("omega", True, TypeError),
        ("lambda_reg", np.bool_(False), TypeError),
    ],
)
def test_h_rejects_invalid_numeric_options(keyword, value, exception):
    with pytest.raises(exception, match=keyword):
        HMatrixBuilder(ADDITIVE, PEDIGREE_IDS, GENOMIC, GENOMIC_IDS).compute(
            **{keyword: value}
        )


def test_h_rejects_regularization_that_overflows_target_blocks():
    huge = np.array([[1e308]])

    with pytest.raises(ValueError, match="lambda_reg.*过大"):
        HMatrixBuilder(huge, ["animal"], huge, ["animal"]).compute(lambda_reg=1e308)


@pytest.mark.parametrize("value", ["false", 1, 0, None, []])
def test_h_requires_an_explicit_boolean_precision_option(value):
    with pytest.raises(TypeError, match="use_float32"):
        HMatrixBuilder(ADDITIVE, PEDIGREE_IDS, GENOMIC, GENOMIC_IDS).compute(
            use_float32=value
        )


def test_h_tau_zero_skips_the_genomic_block_inverse(monkeypatch):
    original = single_step._invert_spd
    warnings = []

    def tracked_inverse(block, warning):
        warnings.append(warning)
        if "G22" in warning:
            raise AssertionError("tau=0 must not invert G22")
        return original(block, warning)

    monkeypatch.setattr(single_step, "_invert_spd", tracked_inverse)
    observed, _ = HMatrixBuilder(
        ADDITIVE,
        PEDIGREE_IDS,
        np.zeros_like(GENOMIC),
        GENOMIC_IDS,
    ).compute(tau=0.0, omega=0.5, lambda_reg=0.01)

    canonical, _ = HMatrixBuilder(
        ADDITIVE,
        PEDIGREE_IDS,
        GENOMIC,
        GENOMIC_IDS,
    ).compute(tau=0.0, omega=0.5, lambda_reg=0.01)
    assert all("G22" not in warning for warning in warnings)
    np.testing.assert_allclose(observed, canonical, rtol=0.0, atol=0.0)


def test_h_tau_zero_fast_path_uses_the_shared_average_symmetry_target():
    base = np.array([[1.0, 0.0], [8e-11, 1.0]])
    omega = 0.999999

    observed, ids = HMatrixBuilder(
        base,
        ["a", "b"],
        np.zeros((2, 2)),
        ["a", "b"],
    ).compute(tau=0.0, omega=omega)

    symmetric_target = np.array([[1.0, 4e-11], [4e-11, 1.0]])
    assert ids == ["a", "b"]
    np.testing.assert_allclose(
        observed,
        symmetric_target / (1.0 - omega),
        rtol=1e-15,
        atol=1e-15,
    )
    np.testing.assert_array_equal(observed, observed.T)


def test_h_cross_block_symmetrization_avoids_finite_addition_overflow():
    maximum = np.finfo(np.float64).max
    additive = np.array(
        [
            [maximum, 0.75 * maximum],
            [0.75 * maximum, maximum],
        ]
    )

    observed, ids = HMatrixBuilder(
        additive,
        ["pedigree-only", "genotyped"],
        np.ones((1, 1)),
        ["genotyped"],
    ).compute(tau=0.0, omega=0.0)

    assert ids == ["pedigree-only", "genotyped"]
    assert np.isfinite(observed).all()
    np.testing.assert_array_equal(observed, additive)
