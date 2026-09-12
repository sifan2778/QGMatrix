from types import SimpleNamespace

import numpy as np
import pytest

import qgmatrix.single_step_inverse as single_step_inverse
from qgmatrix.linalg import invert_spd
from qgmatrix.single_step import HMatrixBuilder, build_hd_matrix


@pytest.fixture
def relationship_inputs():
    rng = np.random.default_rng(20260908)
    base_factor = rng.normal(size=(6, 6))
    genomic_factor = rng.normal(size=(3, 3))
    base = base_factor @ base_factor.T + np.eye(6) * 2.0
    genomic = genomic_factor @ genomic_factor.T + np.eye(3) * 1.5
    base_ids = ["animal-1", "2", "03", "animal-4", "5", "animal-6"]
    genomic_ids = ["5", "2", "animal-6"]
    return base, base_ids, genomic, genomic_ids


@pytest.mark.parametrize(
    ("kind", "tau", "omega"),
    [
        ("H_inverse", 1.0, 1.0),
        ("H_inverse", 0.8, 0.55),
        ("H_D_inverse", 1.2, 0.7),
    ],
)
def test_direct_inverse_matches_inverse_of_canonical_single_step_matrix(
    relationship_inputs, kind, tau, omega
):
    base, base_ids, genomic, genomic_ids = relationship_inputs

    direct = single_step_inverse.build_single_step_inverse(
        base,
        base_ids,
        genomic,
        genomic_ids,
        tau=tau,
        omega=omega,
        kind=kind,
    )
    if kind == "H_inverse":
        single_step, _ = HMatrixBuilder(base, base_ids, genomic, genomic_ids).compute(
            tau=tau, omega=omega, lambda_reg=0.0
        )
    else:
        single_step, _ = build_hd_matrix(
            base,
            base_ids,
            genomic,
            genomic_ids,
            tau=tau,
            omega=omega,
            lambda_reg=0.0,
        )

    np.testing.assert_allclose(
        direct.inverse,
        np.linalg.inv(single_step),
        rtol=2e-12,
        atol=2e-12,
    )
    assert direct.ids == base_ids
    assert direct.kind == kind
    assert direct.genotyped_ids == ["2", "5", "animal-6"]
    assert direct.genotyped_indices == (1, 4, 5)
    assert direct.tau == pytest.approx(tau)
    assert direct.omega == pytest.approx(omega)
    assert direct.diagnostics.fallback == "raise"
    assert direct.diagnostics.fallback_used is False
    assert direct.diagnostics.base_inverse.method == "cholesky"
    assert direct.diagnostics.genomic_inverse.method == "cholesky"
    assert direct.diagnostics.base_subset_inverse.method == "cholesky"


def test_builder_reuses_all_provided_inverse_products_without_solving(
    relationship_inputs, monkeypatch
):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    genotyped_ids = ["2", "5", "animal-6"]
    genotyped_indices = [1, 4, 5]
    base_subset = base[np.ix_(genotyped_indices, genotyped_indices)]

    base_inverse = np.linalg.inv(base)
    genomic_inverse = np.linalg.inv(genomic)
    subset_inverse = np.linalg.inv(base_subset)
    base_order = [5, 0, 3, 1, 4, 2]
    genomic_order = [2, 0, 1]
    subset_order = [2, 0, 1]

    def reject(*_args, **_kwargs):
        raise AssertionError("provided inverse products must be reused")

    monkeypatch.setattr(single_step_inverse, "_computed_inverse", reject)
    result = single_step_inverse.build_single_step_inverse(
        base,
        base_ids,
        genomic,
        genomic_ids,
        tau=0.9,
        omega=0.65,
        base_inverse=base_inverse[np.ix_(base_order, base_order)],
        base_inverse_ids=[base_ids[index] for index in base_order],
        genomic_inverse=genomic_inverse[np.ix_(genomic_order, genomic_order)],
        genomic_inverse_ids=[genomic_ids[index] for index in genomic_order],
        base_subset_inverse=subset_inverse[np.ix_(subset_order, subset_order)],
        base_subset_inverse_ids=[genotyped_ids[index] for index in subset_order],
    )

    expected = base_inverse.copy()
    correction = (
        0.9 * genomic_inverse[np.ix_([1, 0, 2], [1, 0, 2])] - 0.65 * subset_inverse
    )
    expected[np.ix_(genotyped_indices, genotyped_indices)] += correction
    np.testing.assert_allclose(result.inverse, expected, rtol=1e-14, atol=1e-14)
    assert result.diagnostics.base_inverse.source == "provided"
    assert result.diagnostics.genomic_inverse.source == "provided"
    assert result.diagnostics.base_subset_inverse.source == "provided"
    assert result.diagnostics.base_inverse.method == "provided"


def test_pure_assembler_aligns_all_inverse_products_by_id(relationship_inputs):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    genotyped_ids = ["2", "5", "animal-6"]
    genotyped_indices = [1, 4, 5]
    base_inverse = np.linalg.inv(base)
    genomic_inverse = np.linalg.inv(genomic)
    subset_inverse = np.linalg.inv(base[np.ix_(genotyped_indices, genotyped_indices)])
    subset_order = [1, 2, 0]

    result = single_step_inverse.assemble_single_step_inverse(
        SimpleNamespace(matrix=base_inverse, ids=base_ids),
        None,
        SimpleNamespace(inverse=genomic_inverse, ids=genomic_ids),
        None,
        subset_inverse[np.ix_(subset_order, subset_order)],
        [genotyped_ids[index] for index in subset_order],
        tau=0.75,
        omega=0.4,
        kind="H_D_inverse",
    )

    expected = base_inverse.copy()
    expected[np.ix_(genotyped_indices, genotyped_indices)] += (
        0.75 * genomic_inverse[np.ix_([1, 0, 2], [1, 0, 2])] - 0.4 * subset_inverse
    )
    np.testing.assert_allclose(result.inverse, expected, rtol=1e-14, atol=1e-14)
    assert result.kind == "H_D_inverse"
    assert result.diagnostics.fallback is None
    assert result.diagnostics.correction_frobenius == pytest.approx(
        np.linalg.norm(
            0.75 * genomic_inverse[np.ix_([1, 0, 2], [1, 0, 2])] - 0.4 * subset_inverse,
            ord="fro",
        )
    )


def test_pure_assembler_ignores_zero_weighted_inverse_values(relationship_inputs):
    base, base_ids, _, genomic_ids = relationship_inputs
    genotyped_indices = [1, 4, 5]
    base_inverse = np.linalg.inv(base)
    subset_inverse = np.linalg.inv(base[np.ix_(genotyped_indices, genotyped_indices)])
    rejected_if_inspected = SimpleNamespace(
        matrix=np.ones((3, 3)),
        ids=genomic_ids,
        diagnostics=SimpleNamespace(
            method="pinv",
            lambda_reg=0.0,
            fallback_used=True,
            rank=1,
            residual_frobenius=1.0,
            residual_max=1.0,
        ),
    )

    result = single_step_inverse.assemble_single_step_inverse(
        base_inverse,
        base_ids,
        rejected_if_inspected,
        None,
        subset_inverse,
        ["2", "5", "animal-6"],
        tau=0.0,
        omega=0.5,
    )

    expected = base_inverse.copy()
    expected[np.ix_(genotyped_indices, genotyped_indices)] -= 0.5 * subset_inverse
    np.testing.assert_allclose(result.inverse, expected, rtol=1e-14, atol=1e-14)
    assert result.diagnostics.genomic_inverse.method == "unused"


def test_structured_component_diagnostics_are_preserved(relationship_inputs):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    genotyped_indices = [1, 4, 5]
    base_result = invert_spd(base)
    genomic_result = invert_spd(genomic)
    subset_result = invert_spd(base[np.ix_(genotyped_indices, genotyped_indices)])
    labelled_base_product = SimpleNamespace(
        matrix=base_result.inverse,
        ids=base_ids,
        diagnostics=base_result,
        # Mirrors RelationshipMatrix, where ``inverse`` is a method and the
        # already-computed numeric payload lives in ``matrix``.
        inverse=lambda: None,
    )

    result = single_step_inverse.build_single_step_inverse(
        base,
        base_ids,
        genomic,
        genomic_ids,
        base_inverse=labelled_base_product,
        genomic_inverse=SimpleNamespace(
            inverse=genomic_result.inverse,
            ids=genomic_ids,
            diagnostics=genomic_result,
        ),
        base_subset_inverse=subset_result,
    )

    assert result.diagnostics.base_inverse.method == "cholesky"
    assert result.diagnostics.base_inverse.rank == len(base_ids)
    assert result.diagnostics.base_inverse.residual_max == pytest.approx(
        base_result.residual_max
    )
    assert result.diagnostics.genomic_inverse.rank == len(genomic_ids)
    assert result.diagnostics.base_subset_inverse.rank == len(genomic_ids)


def test_nonzero_regularized_inverse_product_is_rejected(relationship_inputs):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    regularized = invert_spd(base, lambda_reg=0.1)

    with pytest.raises(ValueError, match="canonical"):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            genomic,
            genomic_ids,
            base_inverse=regularized,
        )


def test_singular_component_cannot_be_mislabelled_as_exact_h_inverse(
    relationship_inputs,
):
    base, base_ids, _, genomic_ids = relationship_inputs
    singular_genomic = np.ones((3, 3), dtype=np.float64)

    with pytest.raises(np.linalg.LinAlgError, match="fallback='pinv'"):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            singular_genomic,
            genomic_ids,
        )

    with pytest.raises(ValueError, match="does not support fallback='pinv'"):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            singular_genomic,
            genomic_ids,
            fallback="pinv",
        )


def test_degenerate_tau_omega_cannot_be_mislabelled_as_exact_inverse(
    relationship_inputs,
):
    base, base_ids, genomic, genomic_ids = relationship_inputs

    with pytest.raises(ValueError, match="tau=0 requires omega<1"):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            genomic,
            genomic_ids,
            tau=0.0,
            omega=1.0,
        )


def test_unknown_raw_mixed_precision_is_checked_even_for_standard_scaling(
    relationship_inputs,
):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    indices = [1, 4, 5]

    with pytest.raises(ValueError, match="必须正定"):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            genomic,
            genomic_ids,
            genomic_inverse=-np.eye(3),
            genomic_inverse_ids=genomic_ids,
            base_subset_inverse=np.linalg.inv(base[np.ix_(indices, indices)]),
            base_subset_inverse_ids=["2", "5", "animal-6"],
        )


def test_internal_inverse_buffers_are_consumed_but_provided_arrays_are_not(
    relationship_inputs,
    monkeypatch,
):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    original_assemble = single_step_inverse._assemble_aligned
    observed = []

    def inspect(*args, **kwargs):
        observed.append((kwargs["consume_base"], kwargs["consume_genomic"]))
        return original_assemble(*args, **kwargs)

    monkeypatch.setattr(single_step_inverse, "_assemble_aligned", inspect)
    single_step_inverse.build_single_step_inverse(
        base,
        base_ids,
        genomic,
        genomic_ids,
    )

    base_inverse = np.linalg.inv(base)
    genomic_inverse = np.linalg.inv(genomic)
    base_before = base_inverse.copy()
    genomic_before = genomic_inverse.copy()
    single_step_inverse.build_single_step_inverse(
        base,
        base_ids,
        genomic,
        genomic_ids,
        base_inverse=base_inverse,
        genomic_inverse=genomic_inverse,
    )

    assert observed == [(True, True), (False, False)]
    np.testing.assert_array_equal(base_inverse, base_before)
    np.testing.assert_array_equal(genomic_inverse, genomic_before)


def test_direct_path_never_calls_explicit_inverse_or_builds_h(
    relationship_inputs, monkeypatch
):
    base, base_ids, genomic, genomic_ids = relationship_inputs

    def reject(*_args, **_kwargs):
        raise AssertionError("direct identity must use factorizations, not build H")

    monkeypatch.setattr(single_step_inverse.np.linalg, "inv", reject)
    result = single_step_inverse.build_single_step_inverse(
        base, base_ids, genomic, genomic_ids
    )
    assert np.isfinite(result.inverse).all()


def test_genomic_ids_must_be_a_strict_subset_of_base(relationship_inputs):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    invalid_ids = [*genomic_ids[:-1], "not-in-pedigree"]

    with pytest.raises(ValueError, match="必须全部存在于 base"):
        single_step_inverse.build_single_step_inverse(
            base, base_ids, genomic, invalid_ids
        )


def test_subset_inverse_ids_must_match_all_genotyped_ids(relationship_inputs):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    subset_inverse = np.eye(3)

    with pytest.raises(ValueError, match="目标 IDs 完全一致"):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            genomic,
            genomic_ids,
            base_subset_inverse=subset_inverse,
            base_subset_inverse_ids=["2", "5", "wrong"],
        )


def test_explicit_ids_cannot_disagree_with_product_ids(relationship_inputs):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    product = SimpleNamespace(matrix=np.linalg.inv(base), ids=base_ids)

    with pytest.raises(ValueError, match="内嵌 IDs 顺序不一致"):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            genomic,
            genomic_ids,
            base_inverse=product,
            base_inverse_ids=list(reversed(base_ids)),
        )


@pytest.mark.parametrize(
    ("option", "value", "error"),
    [
        ("tau", np.inf, ValueError),
        ("tau", True, TypeError),
        ("omega", "one", TypeError),
        ("symmetry_tol", -1.0, ValueError),
        ("symmetry_tol", False, TypeError),
        ("fallback", "automatic", ValueError),
        ("fallback", None, TypeError),
        ("kind", "H", ValueError),
        ("kind", None, TypeError),
    ],
)
def test_builder_rejects_invalid_public_options(
    relationship_inputs, option, value, error
):
    base, base_ids, genomic, genomic_ids = relationship_inputs
    with pytest.raises(error, match=option):
        single_step_inverse.build_single_step_inverse(
            base,
            base_ids,
            genomic,
            genomic_ids,
            **{option: value},
        )


def test_duplicate_ids_are_rejected_after_string_normalization(relationship_inputs):
    base, _, genomic, genomic_ids = relationship_inputs

    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        single_step_inverse.build_single_step_inverse(
            base,
            [1, "1", "03", "animal-4", "5", "animal-6"],
            genomic,
            genomic_ids,
        )
