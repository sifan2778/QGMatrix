from types import SimpleNamespace

import numpy as np
import pytest

import qgmatrix
import qgmatrix.api as api
import qgmatrix.genomic as genomic
import qgmatrix.genomic_inverse as genomic_inverse
from qgmatrix.provenance import is_sha256_fingerprint, matrix_definition_policy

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


def _direct_vanraden_target(markers, bending_val=0.0, lambda_reg=0.0):
    markers = np.asarray(markers, dtype=np.float64)
    observed_counts = np.sum(~np.isnan(markers), axis=0)
    observed = observed_counts > 0
    frequencies = np.full(markers.shape[1], 0.5, dtype=np.float64)
    frequencies[observed] = np.nansum(markers[:, observed], axis=0) / (
        2 * observed_counts[observed]
    )
    scale = float(np.sum(2 * frequencies[observed] * (1.0 - frequencies[observed])))

    minimum = np.min(np.where(np.isnan(markers), np.inf, markers), axis=0)
    maximum = np.max(np.where(np.isnan(markers), -np.inf, markers), axis=0)
    effective = observed & (minimum < maximum)
    centered = markers[:, effective] - 2 * frequencies[effective]
    centered[np.isnan(centered)] = 0.0
    target = centered @ centered.T / scale
    target.flat[:: target.shape[0] + 1] += bending_val + lambda_reg
    return (
        target,
        scale,
        int(np.count_nonzero(observed)),
        int(np.count_nonzero(effective)),
    )


def _expected_inverse(markers, bending_val=0.0, lambda_reg=0.0):
    target, _, _, _ = _direct_vanraden_target(
        markers,
        bending_val=bending_val,
        lambda_reg=lambda_reg,
    )
    return np.linalg.inv(target)


def test_package_exports_genomic_inverse_api():
    assert qgmatrix.build_g_inverse is api.build_g_inverse
    assert qgmatrix.build_g_inverse_vanraden is genomic_inverse.build_g_inverse_vanraden
    assert qgmatrix.select_g_inverse_method is genomic_inverse.select_g_inverse_method
    assert qgmatrix.DEFAULT_MAX_INVERSE_RESIDUAL == 1e-8


def test_woodbury_residual_quality_gate_rejects_an_unreliable_inverse(fake_bed):
    rng = np.random.default_rng(20260908)
    markers = rng.integers(0, 3, size=(80, 12)).astype(np.float64)
    fake_bed["ill-conditioned"] = (markers, [f"animal-{i}" for i in range(80)])

    with pytest.raises(np.linalg.LinAlgError, match="residual quality gate"):
        genomic_inverse.build_g_inverse_vanraden(
            "ill-conditioned",
            bending_val=1e-14,
            inverse_method="woodbury",
        )

    accepted = genomic_inverse.build_g_inverse_vanraden(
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

    genomic.build_g_matrix_vanraden(
        "geno",
        bending_val=0.07,
        block_size=1,
        _source_provenance=provenance_one,
    )
    genomic.build_g_matrix_vanraden(
        "geno",
        bending_val=0.07,
        block_size=20,
        _source_provenance=provenance_many,
    )
    inverse = genomic_inverse.build_g_inverse_vanraden(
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
def test_woodbury_matches_direct_inverse_with_partial_missing_values(
    fake_bed, block_size
):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)
    bending_val = 0.07
    lambda_reg = 0.03

    result = genomic_inverse.build_g_inverse_vanraden(
        "geno",
        bending_val=bending_val,
        block_size=block_size,
        inverse_method="woodbury",
        lambda_reg=lambda_reg,
    )

    np.testing.assert_allclose(
        result.inverse,
        _expected_inverse(WOODBURY_GENOTYPES, bending_val, lambda_reg),
        rtol=2e-13,
        atol=2e-13,
    )
    assert result.ids == WOODBURY_IDS
    assert result.diagnostics.method == "woodbury"
    assert result.diagnostics.rank == len(WOODBURY_IDS)
    assert result.diagnostics.lambda_reg == pytest.approx(lambda_reg)
    assert result.diagnostics.fallback == "raise"
    assert result.diagnostics.fallback_used is False
    assert result.diagnostics.residual_frobenius < 1e-12
    assert result.diagnostics.residual_max < 1e-12
    assert result.total_ridge == pytest.approx(bending_val + lambda_reg)


def test_cholesky_and_woodbury_invert_the_same_target_without_double_ridge(fake_bed):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)
    options = {"bending_val": 0.07, "lambda_reg": 0.03, "block_size": 2}

    woodbury = genomic_inverse.build_g_inverse_vanraden(
        "geno", inverse_method="woodbury", **options
    )
    cholesky = genomic_inverse.build_g_inverse_vanraden(
        "geno", inverse_method="cholesky", **options
    )
    expected = _expected_inverse(WOODBURY_GENOTYPES, 0.07, 0.03)

    np.testing.assert_allclose(woodbury.inverse, expected, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(cholesky.inverse, expected, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(woodbury.inverse, cholesky.inverse, rtol=2e-13)
    assert woodbury.total_ridge == cholesky.total_ridge == pytest.approx(0.10)
    assert woodbury.diagnostics.lambda_reg == pytest.approx(0.03)
    assert cholesky.diagnostics.lambda_reg == pytest.approx(0.03)


def test_zero_bending_can_use_woodbury_when_lambda_is_positive(fake_bed):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)

    result = genomic_inverse.build_g_inverse_vanraden(
        "geno",
        bending_val=0.0,
        lambda_reg=0.125,
        inverse_method="woodbury",
    )

    np.testing.assert_allclose(
        result.inverse,
        _expected_inverse(WOODBURY_GENOTYPES, 0.0, 0.125),
        rtol=2e-13,
        atol=2e-13,
    )
    assert result.total_ridge == pytest.approx(0.125)


@pytest.mark.parametrize(
    ("individuals", "markers", "ridge", "expected", "reason"),
    [
        (5, 2, 0.1, "woodbury", "effective_marker_dimension_below_half"),
        (4, 2, 0.1, "cholesky", "effective_marker_dimension_at_or_above_half"),
        (3, 2, 0.1, "cholesky", "effective_marker_dimension_at_or_above_half"),
        (5, 0, 0.1, "woodbury", "zero_dual_dimension"),
    ],
)
def test_auto_policy_has_an_exact_strict_two_to_one_boundary(
    individuals, markers, ridge, expected, reason
):
    selection = genomic_inverse.select_g_inverse_method(
        individuals,
        markers,
        ridge,
        inverse_method="auto",
    )

    assert selection.requested_method == "auto"
    assert selection.selected_method == expected
    assert reason in selection.reason
    assert selection.policy == genomic_inverse.AUTO_G_INVERSE_POLICY
    assert selection.policy == "positive-total-ridge-and-2q-lt-n-v1"


def test_explicit_backend_overrides_dimension_policy():
    explicit_cholesky = genomic_inverse.select_g_inverse_method(
        100, 1, 0.1, inverse_method="cholesky"
    )
    explicit_woodbury = genomic_inverse.select_g_inverse_method(
        4, 200, 0.1, inverse_method="woodbury"
    )

    assert explicit_cholesky.selected_method == "cholesky"
    assert explicit_cholesky.reason == "explicit_cholesky"
    assert explicit_woodbury.selected_method == "woodbury"
    assert explicit_woodbury.reason == "explicit_woodbury"


@pytest.mark.parametrize("method", ["auto", "cholesky", "woodbury"])
def test_every_exact_backend_rejects_zero_total_ridge(method):
    with pytest.raises(ValueError, match=r"bending_val \+ lambda_reg > 0"):
        genomic_inverse.select_g_inverse_method(5, 2, 0.0, inverse_method=method)


@pytest.mark.parametrize("method", ["auto", "cholesky", "woodbury"])
def test_builder_rejects_zero_total_ridge_before_opening_source(method):
    with pytest.raises(ValueError, match=r"bending_val \+ lambda_reg > 0"):
        genomic_inverse.build_g_inverse_vanraden(
            "missing",
            bending_val=0.0,
            lambda_reg=0.0,
            inverse_method=method,
        )


def test_auto_integration_uses_woodbury_below_and_cholesky_at_boundary(fake_bed):
    fake_bed["below"] = (WOODBURY_GENOTYPES[:, :2], WOODBURY_IDS)
    fake_bed["equal"] = (BOUNDARY_GENOTYPES, BOUNDARY_IDS)

    below = genomic_inverse.build_g_inverse_vanraden(
        "below", bending_val=0.1, inverse_method="auto"
    )
    equal = genomic_inverse.build_g_inverse_vanraden(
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
        rtol=2e-13,
        atol=2e-13,
    )
    np.testing.assert_allclose(
        equal.inverse,
        _expected_inverse(BOUNDARY_GENOTYPES, 0.1),
        rtol=2e-13,
        atol=2e-13,
    )


def test_all_missing_marker_does_not_change_inverse_scale_or_effective_q(fake_bed):
    without_missing = WOODBURY_GENOTYPES[:, :2]
    with_missing = WOODBURY_GENOTYPES
    fake_bed["without"] = (without_missing, WOODBURY_IDS)
    fake_bed["with"] = (with_missing, WOODBURY_IDS)

    baseline = genomic_inverse.build_g_inverse_vanraden(
        "without", bending_val=0.1, inverse_method="woodbury"
    )
    observed = genomic_inverse.build_g_inverse_vanraden(
        "with", bending_val=0.1, inverse_method="woodbury"
    )

    np.testing.assert_allclose(observed.inverse, baseline.inverse, rtol=1e-14)
    assert observed.scale == pytest.approx(baseline.scale)
    assert observed.observed_marker_count == baseline.observed_marker_count
    assert observed.effective_marker_count == baseline.effective_marker_count == 2
    assert observed.marker_count == baseline.marker_count + 1


def test_constant_heterozygous_columns_contribute_scale_but_not_effective_q(fake_bed):
    markers = np.column_stack(
        (
            np.ones(5, dtype=np.float64),
            np.ones(5, dtype=np.float64),
            np.full(5, np.nan),
        )
    )
    ids = [f"animal-{index}" for index in range(5)]
    fake_bed["constant"] = (markers, ids)

    result = genomic_inverse.build_g_inverse_vanraden(
        "constant",
        bending_val=0.2,
        inverse_method="auto",
        block_size=1,
    )

    assert result.observed_marker_count == 2
    assert result.effective_marker_count == 0
    assert result.scale == pytest.approx(1.0)
    assert result.selection.selected_method == "woodbury"
    assert result.selection.reason == "zero_dual_dimension"
    np.testing.assert_allclose(result.inverse, np.eye(5) / 0.2, rtol=1e-14)


def test_woodbury_path_does_not_materialize_g_or_call_an_explicit_inverse(
    fake_bed, monkeypatch
):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)

    def reject(*_args, **_kwargs):
        raise AssertionError("Woodbury must use factorization and triangular solves")

    monkeypatch.setattr(genomic_inverse, "_build_g_from_prepared", reject)
    monkeypatch.setattr(genomic_inverse.np.linalg, "inv", reject)
    monkeypatch.setattr(genomic_inverse.np, "eye", reject)

    result = genomic_inverse.build_g_inverse_vanraden(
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
        (4, 1, 0.1, "Woodbury", ValueError, "inverse_method"),
        (4, 1, 0.1, None, TypeError, "inverse_method"),
    ],
)
def test_selector_rejects_invalid_counts_ridge_and_method(
    individuals, markers, ridge, method, error, message
):
    with pytest.raises(error, match=message):
        genomic_inverse.select_g_inverse_method(
            individuals,
            markers,
            ridge,
            inverse_method=method,
        )


@pytest.mark.parametrize("block_size", [0, -1, 1.5, True])
def test_builder_rejects_invalid_block_size_before_opening_source(block_size):
    with pytest.raises((TypeError, ValueError), match="block_size"):
        genomic_inverse.build_g_inverse_vanraden("missing", block_size=block_size)


@pytest.mark.parametrize("option", ["bending_val", "lambda_reg"])
@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan, "ridge", True, 1 + 0j])
def test_builder_rejects_invalid_ridges_before_opening_source(option, value):
    kwargs = {option: value}
    with pytest.raises((TypeError, ValueError), match=option):
        genomic_inverse.build_g_inverse_vanraden("missing", **kwargs)


@pytest.mark.parametrize("method", ["Woodbury", "pinv", "", None, True])
def test_builder_rejects_invalid_inverse_method_before_opening_source(method):
    with pytest.raises((TypeError, ValueError), match="inverse_method"):
        genomic_inverse.build_g_inverse_vanraden("missing", inverse_method=method)


def test_builder_rejects_overflowing_total_ridge_before_opening_source():
    largest = np.finfo(np.float64).max
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match=r"bending_val \+ lambda_reg"):
            genomic_inverse.build_g_inverse_vanraden(
                "missing", bending_val=largest, lambda_reg=largest
            )


def test_builder_rejects_unsupported_genotypes_and_duplicate_ids(fake_bed):
    invalid = WOODBURY_GENOTYPES.copy()
    invalid[2, 1] = 1.5
    fake_bed["invalid"] = (invalid, WOODBURY_IDS)
    fake_bed["duplicates"] = (
        WOODBURY_GENOTYPES,
        ["animal", "animal", "three", "four", "five", "six"],
    )

    with pytest.raises(ValueError, match="只能是 0、1、2 或 NaN"):
        genomic_inverse.build_g_inverse_vanraden("invalid")
    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        genomic_inverse.build_g_inverse_vanraden("duplicates")


def test_public_builder_preserves_selection_and_source_metadata(fake_bed):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)

    artifact = api.build_g_inverse(
        "geno",
        bending_val=0.07,
        lambda_reg=0.03,
        block_size=2,
        inverse_method="auto",
    )
    expected_target, scale, observed_count, effective_count = _direct_vanraden_target(
        WOODBURY_GENOTYPES, 0.07, 0.03
    )

    assert artifact.kind == "G_inverse"
    assert artifact.ids == WOODBURY_IDS
    np.testing.assert_allclose(
        artifact.matrix, np.linalg.inv(expected_target), rtol=2e-13, atol=2e-13
    )
    assert artifact.diagnostics is not None
    assert artifact.diagnostics.method == "woodbury"
    assert artifact.metadata["operation"] == "inverse"
    assert artifact.metadata["requested_inverse_method"] == "auto"
    assert artifact.metadata["selected_inverse_method"] == "woodbury"
    assert artifact.metadata["auto_policy"] == genomic_inverse.AUTO_G_INVERSE_POLICY
    assert artifact.metadata["selection_reason"] == (
        "effective_marker_dimension_below_half_individual_dimension"
    )
    assert artifact.metadata["total_ridge"] == pytest.approx(0.10)
    assert artifact.metadata["dense_output_bytes"] == len(WOODBURY_IDS) ** 2 * 8
    source = artifact.metadata["source"]
    assert source["matrix_kind"] == "G"
    source_metadata = dict(source["metadata"])
    assert source_metadata.pop("definition_policy") == matrix_definition_policy("G")
    assert is_sha256_fingerprint(source_metadata.pop("source_factor_fingerprint"))
    assert source_metadata == {
        "method": "VanRaden1",
        "bending_val": 0.07,
        "block_size": 2,
        "individual_count": len(WOODBURY_IDS),
        "marker_count": WOODBURY_GENOTYPES.shape[1],
        "observed_marker_count": observed_count,
        "effective_marker_count": effective_count,
        "scale": scale,
    }


@pytest.mark.parametrize("suffix", [".csv", ".npy", ".npz"])
def test_public_g_inverse_can_be_saved_and_reloaded_in_every_format(
    fake_bed, tmp_path, suffix
):
    fake_bed["geno"] = (WOODBURY_GENOTYPES, WOODBURY_IDS)
    output = tmp_path / f"G_inverse{suffix}"

    artifact = api.build_g_inverse(
        "geno",
        bending_val=0.07,
        lambda_reg=0.03,
        block_size=2,
        inverse_method="auto",
        output_path=output,
    )
    restored = api.load_relationship_matrix(output, kind="G_inverse")

    assert output.exists()
    assert restored.kind == "G_inverse"
    assert restored.ids == WOODBURY_IDS
    np.testing.assert_allclose(restored.matrix, artifact.matrix, rtol=2e-13)
    if suffix == ".npz":
        assert restored.diagnostics is not None
        assert restored.diagnostics.method == "woodbury"
        assert restored.diagnostics.lambda_reg == pytest.approx(0.03)
        assert restored.diagnostics.rank == len(WOODBURY_IDS)
        assert restored.metadata["requested_inverse_method"] == "auto"
        assert restored.metadata["selected_inverse_method"] == "woodbury"
        assert restored.metadata["source"]["metadata"]["bending_val"] == 0.07
    else:
        assert restored.diagnostics is None
        assert set(restored.metadata) == {"matrix_fingerprint"}
        assert restored.metadata["matrix_fingerprint"].startswith("sha256:")


def test_missing_plink_dependency_remains_a_catchable_import_error(monkeypatch):
    monkeypatch.setattr(genomic, "Bed", None)

    with pytest.raises(
        ImportError,
        match=r"pip install 'quantitative-genetics-matrix-toolkit\[plink\]'",
    ):
        api.build_g_inverse("genotypes")
