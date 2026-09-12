from types import SimpleNamespace

import numpy as np
import pytest

import qgmatrix.dominance_inverse as dominance_inverse
import qgmatrix.genomic as genomic

WOODBURY_GENOTYPES = np.array(
    [
        [0.0, 2.0, np.nan],
        [1.0, 1.0, np.nan],
        [2.0, 0.0, np.nan],
        [np.nan, 1.0, np.nan],
        [0.0, np.nan, np.nan],
        [2.0, 2.0, np.nan],
    ],
    dtype=np.float64,
)
WOODBURY_IDS = ["001", "NA", "null", "animal-4", "animal-5", "animal-6"]

BOUNDARY_GENOTYPES = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 1.0],
        [0.0, 2.0],
    ],
    dtype=np.float64,
)
BOUNDARY_IDS = ["one", "two", "three", "four"]

# This factor has full row rank, so its raw D_G is SPD without a ridge.
FULL_RANK_GENOTYPES = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)
FULL_RANK_IDS = ["animal-1", "animal-2", "animal-3"]


class _FakeBedBlock:
    def __init__(self, values):
        self._values = values

    def read(self, dtype):
        return SimpleNamespace(val=np.asarray(self._values, dtype=dtype).copy())


class _FakeBed:
    datasets = {}

    def __init__(self, path, count_A1=False):
        assert count_A1 is False
        markers, ids = self.datasets[path]
        self._markers = np.asarray(markers, dtype=np.float64)
        self.iid_count, self.sid_count = self._markers.shape
        self.iid = np.column_stack(
            (np.repeat("family", self.iid_count), np.asarray(ids, dtype=str))
        )

    def __getitem__(self, key):
        rows, columns = key
        return _FakeBedBlock(self._markers[rows, columns])


@pytest.fixture
def fake_bed(monkeypatch):
    _FakeBed.datasets = {}
    monkeypatch.setattr(genomic, "Bed", _FakeBed)
    return _FakeBed.datasets


def _direct_vitezica_target(markers, bending_val=0.0, lambda_reg=0.0):
    markers = np.asarray(markers, dtype=np.float64)
    observed_counts = np.sum(~np.isnan(markers), axis=0)
    observed = observed_counts > 0
    frequencies = np.full(markers.shape[1], 0.5, dtype=np.float64)
    frequencies[observed] = np.nansum(markers[:, observed], axis=0) / (
        2 * observed_counts[observed]
    )
    effective = observed & (frequencies > 0.0) & (frequencies < 1.0)
    active_markers = markers[:, effective]
    active_frequencies = frequencies[effective]
    complements = 1.0 - active_frequencies
    encoded = np.where(
        active_markers == 0,
        -2 * active_frequencies**2,
        np.where(
            active_markers == 1,
            2 * active_frequencies * complements,
            np.where(active_markers == 2, -2 * complements**2, 0.0),
        ),
    )
    scale = float(
        np.sum((2 * frequencies[observed] * (1 - frequencies[observed])) ** 2)
    )
    target = encoded @ encoded.T / scale
    target.flat[:: target.shape[0] + 1] += bending_val + lambda_reg
    return (
        target,
        scale,
        int(np.count_nonzero(observed)),
        int(np.count_nonzero(effective)),
    )


def _expected_inverse(markers, bending_val=0.0, lambda_reg=0.0):
    target, _, _, _ = _direct_vitezica_target(
        markers,
        bending_val=bending_val,
        lambda_reg=lambda_reg,
    )
    return np.linalg.inv(target)


def test_woodbury_residual_quality_gate_rejects_an_unreliable_inverse(fake_bed):
    rng = np.random.default_rng(20260909)
    markers = rng.integers(0, 3, size=(80, 12)).astype(np.float64)
    fake_bed["ill-conditioned"] = (
        markers,
        [f"animal-{index}" for index in range(80)],
    )

    with pytest.raises(np.linalg.LinAlgError, match="residual quality gate"):
        dominance_inverse.build_dg_inverse_vitezica(
            "ill-conditioned",
            bending_val=1e-14,
            inverse_method="woodbury",
        )

    accepted = dominance_inverse.build_dg_inverse_vitezica(
        "ill-conditioned",
        bending_val=1e-14,
        inverse_method="woodbury",
        max_residual=1.0,
    )
    assert accepted.diagnostics.residual_max > 1e-8
    assert accepted.max_residual == 1.0


def test_factor_identity_is_stable_across_builder_and_block_sizes(fake_bed):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)
    provenance_one = {}
    provenance_many = {}

    genomic.build_d_matrix_vitezica(
        "geno",
        bending_val=0.07,
        block_size=1,
        _source_provenance=provenance_one,
    )
    genomic.build_d_matrix_vitezica(
        "geno",
        bending_val=0.07,
        block_size=20,
        _source_provenance=provenance_many,
    )
    inverse = dominance_inverse.build_dg_inverse_vitezica(
        "geno",
        bending_val=0.07,
        block_size=2,
        inverse_method="woodbury",
    )

    assert (
        provenance_one["source_factor_fingerprint"]
        == provenance_many["source_factor_fingerprint"]
        == inverse.source_factor_fingerprint
    )


@pytest.mark.parametrize("block_size", [1, 2, 20])
def test_woodbury_matches_direct_vitezica_inverse_with_missing_values(
    fake_bed, block_size
):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)

    result = dominance_inverse.build_dg_inverse_vitezica(
        "geno",
        bending_val=0.07,
        lambda_reg=0.03,
        block_size=block_size,
        inverse_method="woodbury",
    )

    np.testing.assert_allclose(
        result.inverse,
        _expected_inverse(WOODBURY_GENOTYPES, 0.07, 0.03),
        rtol=3e-13,
        atol=3e-13,
    )
    assert result.ids == WOODBURY_IDS
    assert result.source_format == "plink"
    assert result.diagnostics.method == "woodbury"
    assert result.diagnostics.rank == len(WOODBURY_IDS)
    assert result.diagnostics.lambda_reg == pytest.approx(0.03)
    assert result.diagnostics.fallback == "raise"
    assert result.diagnostics.fallback_used is False
    assert result.diagnostics.residual_frobenius < 1e-12
    assert result.diagnostics.residual_max < 1e-12
    assert result.total_ridge == pytest.approx(0.10)


def test_cholesky_and_woodbury_invert_exactly_the_same_regularized_target(fake_bed):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)
    options = {"bending_val": 0.07, "lambda_reg": 0.03, "block_size": 2}

    woodbury = dominance_inverse.build_dg_inverse_vitezica(
        "geno", inverse_method="woodbury", **options
    )
    cholesky = dominance_inverse.build_dg_inverse_vitezica(
        "geno", inverse_method="cholesky", **options
    )
    expected = _expected_inverse(WOODBURY_GENOTYPES, 0.07, 0.03)

    np.testing.assert_allclose(woodbury.inverse, expected, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(cholesky.inverse, expected, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(woodbury.inverse, cholesky.inverse, rtol=3e-13)
    assert woodbury.total_ridge == cholesky.total_ridge == pytest.approx(0.10)


def test_inverse_target_matches_the_existing_public_vitezica_builder(fake_bed):
    markers = np.column_stack(
        (
            WOODBURY_GENOTYPES[:, :2],
            np.zeros(len(WOODBURY_IDS)),
            np.ones(len(WOODBURY_IDS)),
        )
    )
    fake_bed["geno"] = (markers, WOODBURY_IDS)
    bending_val = 0.08
    lambda_reg = 0.025

    source_matrix, source_ids = genomic.build_d_matrix_vitezica(
        "geno", block_size=2, bending_val=bending_val
    )
    result = dominance_inverse.build_dg_inverse_vitezica(
        "geno",
        block_size=2,
        bending_val=bending_val,
        lambda_reg=lambda_reg,
        inverse_method="woodbury",
    )
    target = source_matrix.copy()
    target.flat[:: target.shape[0] + 1] += lambda_reg

    assert result.ids == source_ids
    np.testing.assert_allclose(
        result.inverse,
        np.linalg.inv(target),
        rtol=3e-13,
        atol=3e-13,
    )


def test_zero_bending_can_use_woodbury_when_lambda_is_positive(fake_bed):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)

    result = dominance_inverse.build_dg_inverse_vitezica(
        "geno",
        bending_val=0.0,
        lambda_reg=0.125,
        inverse_method="woodbury",
    )

    np.testing.assert_allclose(
        result.inverse,
        _expected_inverse(WOODBURY_GENOTYPES, 0.0, 0.125),
        rtol=3e-13,
        atol=3e-13,
    )


def test_csv_and_plink_sources_use_the_same_target(fake_bed, tmp_path):
    markers = WOODBURY_GENOTYPES[:, :2]
    fake_bed["geno"] = (markers, WOODBURY_IDS)
    csv_path = tmp_path / "genotypes.CSV"
    csv_path.write_text(
        "ID,m1,m2\n001,0,2\nNA,1,1\nnull,2,0\nanimal-4,,1\nanimal-5,0,\nanimal-6,2,2\n",
        encoding="utf-8",
    )

    plink = dominance_inverse.build_dg_inverse_vitezica(
        "geno", bending_val=0.1, inverse_method="woodbury", block_size=1
    )
    csv = dominance_inverse.build_dg_inverse_vitezica(
        csv_path, bending_val=0.1, inverse_method="woodbury", block_size=1
    )

    assert csv.ids == plink.ids == WOODBURY_IDS
    assert csv.source_format == "csv"
    assert plink.source_format == "plink"
    np.testing.assert_allclose(csv.inverse, plink.inverse, rtol=3e-13, atol=3e-13)


@pytest.mark.parametrize(
    ("individuals", "markers", "ridge", "expected", "reason"),
    [
        (5, 2, 0.1, "woodbury", "effective_marker_dimension_below_half"),
        (4, 2, 0.1, "cholesky", "effective_marker_dimension_at_or_above_half"),
        (3, 2, 0.1, "cholesky", "effective_marker_dimension_at_or_above_half"),
        (5, 0, 0.1, "woodbury", "zero_dual_dimension"),
        (5, 2, 0.0, "cholesky", "zero_total_ridge_requires_cholesky"),
    ],
)
def test_auto_policy_has_an_exact_ridge_and_two_to_one_boundary(
    individuals, markers, ridge, expected, reason
):
    selection = dominance_inverse.select_dg_inverse_method(
        individuals,
        markers,
        ridge,
        inverse_method="auto",
    )

    assert selection.requested_method == "auto"
    assert selection.selected_method == expected
    assert reason in selection.reason
    assert selection.policy == dominance_inverse.AUTO_DG_INVERSE_POLICY
    assert selection.policy == "vitezica-woodbury-positive-ridge-and-2q-lt-n-v1"


def test_explicit_backend_overrides_only_the_positive_ridge_dimension_policy():
    explicit_cholesky = dominance_inverse.select_dg_inverse_method(
        100, 1, 0.0, inverse_method="cholesky"
    )
    explicit_woodbury = dominance_inverse.select_dg_inverse_method(
        4, 200, 0.1, inverse_method="woodbury"
    )

    assert explicit_cholesky.selected_method == "cholesky"
    assert explicit_cholesky.reason == "explicit_cholesky"
    assert explicit_woodbury.selected_method == "woodbury"
    assert explicit_woodbury.reason == "explicit_woodbury"


def test_explicit_woodbury_rejects_zero_ridge_before_opening_source():
    with pytest.raises(ValueError, match=r"Woodbury.*bending_val \+ lambda_reg > 0"):
        dominance_inverse.build_dg_inverse_vitezica(
            "missing",
            bending_val=0.0,
            lambda_reg=0.0,
            inverse_method="woodbury",
        )


@pytest.mark.parametrize("method", ["auto", "cholesky"])
def test_zero_ridge_raw_spd_dg_is_inverted_by_cholesky(fake_bed, method):
    fake_bed["full-rank"] = (FULL_RANK_GENOTYPES, FULL_RANK_IDS)

    result = dominance_inverse.build_dg_inverse_vitezica(
        "full-rank",
        bending_val=0.0,
        lambda_reg=0.0,
        inverse_method=method,
    )

    np.testing.assert_allclose(
        result.inverse,
        _expected_inverse(FULL_RANK_GENOTYPES),
        rtol=2e-12,
        atol=2e-12,
    )
    assert result.selection.selected_method == "cholesky"
    assert result.diagnostics.method == "cholesky"
    if method == "auto":
        assert result.selection.reason == "zero_total_ridge_requires_cholesky"


def test_zero_ridge_rank_deficient_dg_has_actionable_exact_inverse_error(fake_bed):
    fake_bed["rank-deficient"] = (WOODBURY_GENOTYPES[:, :2], WOODBURY_IDS)

    with pytest.raises(
        np.linalg.LinAlgError, match="positive bending_val or lambda_reg"
    ):
        dominance_inverse.build_dg_inverse_vitezica(
            "rank-deficient",
            bending_val=0.0,
            lambda_reg=0.0,
            inverse_method="auto",
        )


def test_auto_integration_uses_woodbury_below_and_cholesky_at_boundary(fake_bed):
    fake_bed["below"] = (WOODBURY_GENOTYPES[:, :2], WOODBURY_IDS)
    fake_bed["equal"] = (BOUNDARY_GENOTYPES, BOUNDARY_IDS)

    below = dominance_inverse.build_dg_inverse_vitezica(
        "below", bending_val=0.1, inverse_method="auto"
    )
    equal = dominance_inverse.build_dg_inverse_vitezica(
        "equal", bending_val=0.1, inverse_method="auto"
    )

    assert below.effective_marker_count == 2
    assert below.individual_count == 6
    assert below.selection.selected_method == "woodbury"
    assert equal.effective_marker_count == 2
    assert equal.individual_count == 4
    assert equal.selection.selected_method == "cholesky"
    np.testing.assert_allclose(
        below.inverse,
        _expected_inverse(WOODBURY_GENOTYPES[:, :2], 0.1),
        rtol=3e-13,
        atol=3e-13,
    )
    np.testing.assert_allclose(
        equal.inverse,
        _expected_inverse(BOUNDARY_GENOTYPES, 0.1),
        rtol=3e-13,
        atol=3e-13,
    )


def test_all_missing_and_fixed_homozygous_markers_do_not_change_dg_inverse(
    fake_bed,
):
    baseline = WOODBURY_GENOTYPES[:, :2]
    extended = np.column_stack(
        (
            baseline,
            np.full(baseline.shape[0], np.nan),
            np.zeros(baseline.shape[0]),
            np.full(baseline.shape[0], 2.0),
        )
    )
    fake_bed["baseline"] = (baseline, WOODBURY_IDS)
    fake_bed["extended"] = (extended, WOODBURY_IDS)

    reference = dominance_inverse.build_dg_inverse_vitezica(
        "baseline", bending_val=0.1, inverse_method="woodbury"
    )
    observed = dominance_inverse.build_dg_inverse_vitezica(
        "extended", bending_val=0.1, inverse_method="woodbury", block_size=1
    )

    np.testing.assert_allclose(observed.inverse, reference.inverse, rtol=3e-13)
    assert observed.scale == pytest.approx(reference.scale)
    assert observed.effective_marker_count == reference.effective_marker_count == 2
    assert observed.observed_marker_count == reference.observed_marker_count + 2
    assert observed.marker_count == reference.marker_count + 3


def test_constant_heterozygous_marker_is_a_nonzero_dominance_factor(fake_bed):
    markers = np.column_stack((WOODBURY_GENOTYPES[:, :2], np.ones(len(WOODBURY_IDS))))
    fake_bed["heterozygous"] = (markers, WOODBURY_IDS)

    result = dominance_inverse.build_dg_inverse_vitezica(
        "heterozygous", bending_val=0.1, inverse_method="woodbury"
    )

    assert result.observed_marker_count == 3
    assert result.effective_marker_count == 3
    np.testing.assert_allclose(
        result.inverse,
        _expected_inverse(markers, bending_val=0.1),
        rtol=3e-13,
        atol=3e-13,
    )


def test_woodbury_path_never_materializes_dg_or_calls_explicit_inverse(
    fake_bed, monkeypatch
):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)

    def reject(*_args, **_kwargs):
        raise AssertionError("Woodbury must use factorization and triangular solves")

    monkeypatch.setattr(dominance_inverse, "_build_d_from_prepared", reject)
    monkeypatch.setattr(dominance_inverse.np.linalg, "inv", reject)
    monkeypatch.setattr(dominance_inverse.scipy.linalg, "inv", reject)
    monkeypatch.setattr(dominance_inverse.np, "eye", reject)

    result = dominance_inverse.build_dg_inverse_vitezica(
        "geno", bending_val=0.1, inverse_method="woodbury"
    )

    assert result.diagnostics.method == "woodbury"
    assert np.isfinite(result.inverse).all()


@pytest.mark.parametrize(
    ("individuals", "markers", "ridge", "method", "error", "message"),
    [
        (0, 1, 0.1, "auto", ValueError, "individual_count"),
        (True, 1, 0.1, "auto", TypeError, "individual_count"),
        (4, -1, 0.1, "auto", ValueError, "effective_marker_count"),
        (4, True, 0.1, "auto", TypeError, "effective_marker_count"),
        (4, 1, -0.1, "auto", ValueError, "total_ridge"),
        (4, 1, np.inf, "auto", ValueError, "total_ridge"),
        (4, 1, 0.1, "bad", ValueError, "inverse_method"),
        (4, 1, 0.1, 1, TypeError, "inverse_method"),
    ],
)
def test_selector_rejects_invalid_public_options(
    individuals, markers, ridge, method, error, message
):
    with pytest.raises(error, match=message):
        dominance_inverse.select_dg_inverse_method(
            individuals,
            markers,
            ridge,
            inverse_method=method,
        )


@pytest.mark.parametrize("method", ["invalid", 1, None])
def test_builder_rejects_invalid_method_before_opening_source(method):
    with pytest.raises((TypeError, ValueError), match="inverse_method"):
        dominance_inverse.build_dg_inverse_vitezica("missing", inverse_method=method)


@pytest.mark.parametrize("block_size", [0, -1, 1.5, True])
def test_builder_rejects_invalid_block_size_before_opening_source(block_size):
    with pytest.raises((TypeError, ValueError), match="block_size"):
        dominance_inverse.build_dg_inverse_vitezica("missing", block_size=block_size)


@pytest.mark.parametrize("name", ["bending_val", "lambda_reg"])
@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan, "ridge", True, 1 + 0j])
def test_builder_rejects_invalid_ridge_before_opening_source(name, value):
    options = {name: value}
    with pytest.raises((TypeError, ValueError), match=name):
        dominance_inverse.build_dg_inverse_vitezica("missing", **options)


def test_builder_rejects_overflowing_total_ridge_before_opening_source():
    largest = np.finfo(np.float64).max
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match=r"bending_val \+ lambda_reg"):
            dominance_inverse.build_dg_inverse_vitezica(
                "missing", bending_val=largest, lambda_reg=largest
            )


def test_builder_rejects_bad_genotypes_duplicate_ids_and_zero_information(fake_bed):
    invalid = WOODBURY_GENOTYPES.copy()
    invalid[2, 1] = 1.5
    fake_bed["invalid"] = (invalid, WOODBURY_IDS)
    fake_bed["duplicates"] = (
        WOODBURY_GENOTYPES,
        ["animal", "animal", "three", "four", "five", "six"],
    )
    fake_bed["fixed"] = (
        np.zeros((len(WOODBURY_IDS), 3), dtype=np.float64),
        WOODBURY_IDS,
    )

    with pytest.raises(ValueError, match="只能是 0、1、2 或 NaN"):
        dominance_inverse.build_dg_inverse_vitezica("invalid")
    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        dominance_inverse.build_dg_inverse_vitezica("duplicates")
    with pytest.raises(ValueError, match="有效 SNP 均无多态信息"):
        dominance_inverse.build_dg_inverse_vitezica("fixed")


def test_missing_plink_dependency_is_a_catchable_import_error(monkeypatch):
    monkeypatch.setattr(genomic, "Bed", None)

    with pytest.raises(
        ImportError,
        match=r"pip install 'quantitative-genetics-matrix-toolkit\[plink\]'",
    ):
        dominance_inverse.build_dg_inverse_vitezica("genotypes")


def test_csv_rejects_invalid_source_contracts(tmp_path):
    no_markers = tmp_path / "no-markers.csv"
    no_markers.write_text("ID\nanimal-1\n", encoding="utf-8")
    bad_values = tmp_path / "bad-values.csv"
    bad_values.write_text("ID,m1\nanimal-1,1.5\n", encoding="utf-8")
    duplicates = tmp_path / "duplicates.csv"
    duplicates.write_text("ID,m1\nanimal,0\nanimal,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="至少一个 SNP"):
        dominance_inverse.build_dg_inverse_vitezica(no_markers)
    with pytest.raises(ValueError, match="只能是 0、1、2 或 NaN"):
        dominance_inverse.build_dg_inverse_vitezica(bad_values)
    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        dominance_inverse.build_dg_inverse_vitezica(duplicates)
