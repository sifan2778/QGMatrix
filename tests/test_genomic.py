from types import SimpleNamespace

import numpy as np
import pytest

import qgmatrix.api as matrix_api
import qgmatrix.genomic as genomic

GENOTYPES = np.array(
    [
        [0.0, 1.0, 2.0, np.nan, 0.0],
        [1.0, 1.0, 2.0, 1.0, 2.0],
        [2.0, 0.0, 1.0, 2.0, 1.0],
        [1.0, 2.0, 0.0, 1.0, np.nan],
    ],
    dtype=np.float64,
)
GENOTYPE_IDS = ["animal-1", "animal-2", "animal-3", "animal-4"]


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


def _allele_frequencies(markers):
    observed = np.sum(~np.isnan(markers), axis=0)
    return np.nansum(markers, axis=0) / (2 * observed)


def _direct_vanraden(markers, bending):
    frequencies = _allele_frequencies(markers)
    centered = markers - 2 * frequencies
    centered[np.isnan(centered)] = 0.0
    scale = np.sum(2 * frequencies * (1 - frequencies))
    return centered @ centered.T / scale + np.eye(markers.shape[0]) * bending


def _direct_vitezica(markers):
    frequencies = _allele_frequencies(markers)
    complements = 1 - frequencies
    encoded = np.where(
        markers == 0,
        -2 * frequencies**2,
        np.where(
            markers == 1,
            2 * frequencies * complements,
            np.where(markers == 2, -2 * complements**2, 0.0),
        ),
    )
    scale = np.sum((2 * frequencies * complements) ** 2)
    return encoded @ encoded.T / scale


@pytest.mark.parametrize(
    "builder",
    [
        genomic.build_g_matrix_vanraden,
        genomic.build_d_matrix_vitezica,
        matrix_api.build_g,
        matrix_api.build_dg,
    ],
    ids=["low-level-G", "low-level-D_G", "high-level-G", "high-level-D_G"],
)
def test_plink_builders_raise_import_error_for_missing_optional_dependency(
    monkeypatch, builder
):
    monkeypatch.setattr(genomic, "Bed", None)

    with pytest.raises(
        ImportError,
        match=r"pip install 'quantitative-genetics-matrix-toolkit\[plink\]'",
    ):
        builder("genotypes")


@pytest.mark.parametrize("block_size", [1, 2, 20])
def test_g_matches_direct_formula_independently_of_block_size(fake_bed, block_size):
    fake_bed["geno"] = (GENOTYPES, GENOTYPE_IDS)
    bending = 0.037

    observed, ids = genomic.build_g_matrix_vanraden(
        "geno", bending_val=bending, block_size=block_size
    )

    assert ids == GENOTYPE_IDS
    np.testing.assert_allclose(
        observed,
        _direct_vanraden(GENOTYPES, bending),
        rtol=1e-13,
        atol=1e-13,
    )


@pytest.mark.parametrize("block_size", [1, 2, 20])
def test_dg_matches_direct_formula_independently_of_block_size(fake_bed, block_size):
    fake_bed["geno"] = (GENOTYPES, GENOTYPE_IDS)

    observed, ids = genomic.build_d_matrix_vitezica("geno", block_size=block_size)

    assert ids == GENOTYPE_IDS
    np.testing.assert_allclose(
        observed,
        _direct_vitezica(GENOTYPES),
        rtol=1e-13,
        atol=1e-13,
    )


def test_e_is_the_hadamard_square_without_mutating_g():
    additive = np.array([[1.2, -0.25], [-0.25, 0.8]], dtype=np.float64)
    original = additive.copy()

    epistatic = genomic.build_e_matrix_hadamard(additive)

    np.testing.assert_array_equal(epistatic, original * original)
    np.testing.assert_array_equal(additive, original)


def test_dg_csv_can_explicitly_reproduce_the_legacy_fixed_ridge(tmp_path):
    csv_path = tmp_path / "genotypes.csv"
    csv_path.write_text(
        "ID,m1,m2,m3\nanimal-1,0,1,2\nanimal-2,1,1,0\nanimal-3,2,0,1\n",
        encoding="utf-8",
    )
    markers = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])

    observed, ids = genomic.build_d_matrix_vitezica(str(csv_path), bending_val=0.001)

    assert ids == ["animal-1", "animal-2", "animal-3"]
    expected = _direct_vitezica(markers) + np.eye(3) * 0.001
    np.testing.assert_allclose(observed, expected, rtol=1e-13, atol=1e-13)


def test_dg_csv_suffix_is_case_insensitive(tmp_path):
    csv_path = tmp_path / "genotypes.CSV"
    csv_path.write_text(
        "ID,m1,m2,m3\nanimal-1,0,1,2\nanimal-2,1,1,0\nanimal-3,2,0,1\n",
        encoding="utf-8",
    )
    markers = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])

    observed, ids = genomic.build_d_matrix_vitezica(str(csv_path))

    assert ids == ["animal-1", "animal-2", "animal-3"]
    np.testing.assert_allclose(
        observed,
        _direct_vitezica(markers),
        rtol=1e-13,
        atol=1e-13,
    )


def test_dg_default_and_explicit_ridge_are_format_independent(fake_bed, tmp_path):
    markers = np.array(
        [[0.0, 1.0, 2.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ids = GENOTYPE_IDS[:3]
    fake_bed["geno"] = (markers, ids)
    csv_path = tmp_path / "genotypes.csv"
    csv_path.write_text(
        "ID,m1,m2,m3\nanimal-1,0,1,2\nanimal-2,1,1,0\nanimal-3,2,0,1\n",
        encoding="utf-8",
    )

    raw_bed, bed_ids = genomic.build_d_matrix_vitezica("geno", 2)
    raw_csv, csv_ids = genomic.build_d_matrix_vitezica(str(csv_path), 2)
    ridge_bed, _ = genomic.build_d_matrix_vitezica("geno", 2, bending_val=0.001)
    ridge_csv, _ = genomic.build_d_matrix_vitezica(str(csv_path), 2, bending_val=0.001)

    assert bed_ids == csv_ids == ids
    np.testing.assert_allclose(raw_bed, raw_csv, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ridge_bed, ridge_csv, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        ridge_bed - raw_bed,
        np.eye(3) * 0.001,
        rtol=1e-13,
        atol=1e-13,
    )


def test_dg_csv_uses_observed_samples_for_marker_frequencies(tmp_path):
    csv_path = tmp_path / "genotypes-with-missing.csv"
    csv_path.write_text(
        "ID,m1,m2,m3\nanimal-1,0,1,\nanimal-2,1,,2\nanimal-3,2,0,1\n",
        encoding="utf-8",
    )
    markers = np.array([[0.0, 1.0, np.nan], [1.0, np.nan, 2.0], [2.0, 0.0, 1.0]])

    observed, _ = genomic.build_d_matrix_vitezica(str(csv_path))

    expected = _direct_vitezica(markers)
    np.testing.assert_allclose(observed, expected, rtol=1e-13, atol=1e-13)


def test_dg_csv_preserves_text_ids_and_standard_missing_tokens(tmp_path):
    csv_path = tmp_path / "text-ids.csv"
    csv_path.write_text(
        "ID,m1,m2,m3\n001,0,NA,2\nNA,1,1,0\nnull,2,0,1\n",
        encoding="utf-8",
    )
    markers = np.array([[0.0, np.nan, 2.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]])

    observed, ids = genomic.build_d_matrix_vitezica(str(csv_path))

    assert ids == ["001", "NA", "null"]
    expected = _direct_vitezica(markers)
    np.testing.assert_allclose(observed, expected, rtol=1e-13, atol=1e-13)


def test_dg_csv_rejects_duplicate_ids(tmp_path):
    csv_path = tmp_path / "duplicate-ids.csv"
    csv_path.write_text(
        "ID,m1,m2\n001,0,1\n001,1,0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        genomic.build_d_matrix_vitezica(str(csv_path))


@pytest.mark.parametrize("matrix_kind", ["G", "D_G"])
def test_all_missing_snp_does_not_change_relationship_matrix(fake_bed, matrix_kind):
    fake_bed["base"] = (GENOTYPES, GENOTYPE_IDS)
    with_all_missing = np.column_stack((GENOTYPES, np.full(GENOTYPES.shape[0], np.nan)))
    fake_bed["with-all-missing"] = (with_all_missing, GENOTYPE_IDS)

    if matrix_kind == "G":
        baseline, _ = genomic.build_g_matrix_vanraden(
            "base", bending_val=0.0, block_size=2
        )
        observed, _ = genomic.build_g_matrix_vanraden(
            "with-all-missing", bending_val=0.0, block_size=2
        )
    else:
        baseline, _ = genomic.build_d_matrix_vitezica("base", block_size=2)
        observed, _ = genomic.build_d_matrix_vitezica("with-all-missing", block_size=2)

    np.testing.assert_allclose(observed, baseline, rtol=1e-13, atol=1e-13)


def test_all_missing_csv_snp_does_not_change_dg(tmp_path):
    base_path = tmp_path / "base.csv"
    base_path.write_text(
        "ID,m1,m2\nanimal-1,0,1\nanimal-2,1,1\nanimal-3,2,0\n",
        encoding="utf-8",
    )
    extended_path = tmp_path / "with-all-missing.csv"
    extended_path.write_text(
        "ID,m1,m2,missing\nanimal-1,0,1,\nanimal-2,1,1,\nanimal-3,2,0,\n",
        encoding="utf-8",
    )

    baseline, baseline_ids = genomic.build_d_matrix_vitezica(str(base_path))
    observed, observed_ids = genomic.build_d_matrix_vitezica(str(extended_path))

    assert observed_ids == baseline_ids
    np.testing.assert_allclose(observed, baseline, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("matrix_kind", ["G", "D_G"])
@pytest.mark.parametrize("bad_value", [np.inf, -np.inf, -1.0, 0.5, 3.0])
def test_plink_builders_reject_unsupported_genotype_values(
    fake_bed, matrix_kind, bad_value
):
    markers = GENOTYPES.copy()
    markers[1, 2] = bad_value
    fake_bed["invalid"] = (markers, GENOTYPE_IDS)

    with pytest.raises(ValueError, match="0、1、2 或 NaN") as error:
        if matrix_kind == "G":
            genomic.build_g_matrix_vanraden("invalid", bending_val=0.0)
        else:
            genomic.build_d_matrix_vitezica("invalid")

    assert "SNP 索引 2" in str(error.value)


@pytest.mark.parametrize("bad_value", ["inf", "-inf", "-1", "0.5", "3"])
def test_csv_dg_rejects_unsupported_genotype_values(tmp_path, bad_value):
    csv_path = tmp_path / "invalid.csv"
    csv_path.write_text(
        f"ID,m1,m2\nanimal-1,0,1\nanimal-2,1,{bad_value}\nanimal-3,2,0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="0、1、2 或 NaN") as error:
        genomic.build_d_matrix_vitezica(str(csv_path))

    assert "SNP 索引 1" in str(error.value)


@pytest.mark.parametrize("matrix_kind", ["G", "D_G"])
@pytest.mark.parametrize("fill_value", [0.0, np.nan])
def test_plink_builders_reject_zero_information_marker_sets(
    fake_bed, matrix_kind, fill_value
):
    markers = np.full((3, 4), fill_value, dtype=np.float64)
    fake_bed["uninformative"] = (markers, GENOTYPE_IDS[:3])

    with pytest.raises(ValueError, match="有效 SNP 均无多态信息"):
        if matrix_kind == "G":
            genomic.build_g_matrix_vanraden("uninformative")
        else:
            genomic.build_d_matrix_vitezica("uninformative")


@pytest.mark.parametrize("fill_value", ["0", ""])
def test_csv_dg_rejects_zero_information_marker_sets(tmp_path, fill_value):
    csv_path = tmp_path / "uninformative.csv"
    csv_path.write_text(
        "ID,m1,m2\n"
        f"animal-1,{fill_value},{fill_value}\n"
        f"animal-2,{fill_value},{fill_value}\n"
        f"animal-3,{fill_value},{fill_value}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="有效 SNP 均无多态信息"):
        genomic.build_d_matrix_vitezica(str(csv_path))


def test_dg_builders_do_not_tile_frequency_vectors(fake_bed, tmp_path, monkeypatch):
    fake_bed["geno"] = (GENOTYPES, GENOTYPE_IDS)
    csv_path = tmp_path / "genotypes.csv"
    csv_path.write_text(
        "ID,m1,m2,m3\nanimal-1,0,1,2\nanimal-2,1,1,0\nanimal-3,2,0,1\n",
        encoding="utf-8",
    )

    def reject_tile(*args, **kwargs):
        raise AssertionError("D_G encoding must use broadcasting instead of np.tile")

    monkeypatch.setattr(genomic.np, "tile", reject_tile)

    genomic.build_d_matrix_vitezica("geno", block_size=2)
    genomic.build_d_matrix_vitezica(str(csv_path))


@pytest.mark.parametrize("block_size", [0, -1, 1.5, True])
@pytest.mark.parametrize("matrix_kind", ["G", "D_G", "frequency"])
def test_genomic_entry_points_reject_invalid_block_sizes(
    fake_bed, matrix_kind, block_size
):
    fake_bed["geno"] = (GENOTYPES, GENOTYPE_IDS)
    with pytest.raises((TypeError, ValueError), match="block_size"):
        if matrix_kind == "G":
            genomic.build_g_matrix_vanraden("geno", block_size=block_size)
        elif matrix_kind == "D_G":
            genomic.build_d_matrix_vitezica("geno", block_size=block_size)
        else:
            reader = _FakeBed("geno", count_A1=False)
            genomic.calculate_allele_frequencies(reader, block_size=block_size)


@pytest.mark.parametrize("bending", [-1.0, np.inf, np.nan, "ridge", True, 1 + 0j])
def test_g_rejects_invalid_bending(fake_bed, bending):
    fake_bed["geno"] = (GENOTYPES, GENOTYPE_IDS)

    with pytest.raises((TypeError, ValueError), match="bending_val"):
        genomic.build_g_matrix_vanraden("geno", bending_val=bending)


@pytest.mark.parametrize("bending", [-1.0, np.inf, np.nan, "ridge", True, 1 + 0j])
@pytest.mark.parametrize("source", ["geno", "genotypes.csv"])
def test_dg_rejects_invalid_bending_before_reading_source(source, bending):
    with pytest.raises((TypeError, ValueError), match="bending_val"):
        genomic.build_d_matrix_vitezica(source, bending_val=bending)


def test_plink_builders_reject_duplicate_ids(fake_bed):
    duplicate_ids = ["animal-1", "animal-1", "animal-3", "animal-4"]
    fake_bed["geno"] = (GENOTYPES, duplicate_ids)

    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        genomic.build_g_matrix_vanraden("geno", bending_val=0.0)
    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        genomic.build_d_matrix_vitezica("geno")


def test_dense_ridges_do_not_allocate_identity_matrices(
    fake_bed, tmp_path, monkeypatch
):
    fake_bed["geno"] = (GENOTYPES, GENOTYPE_IDS)
    csv_path = tmp_path / "genotypes.csv"
    csv_path.write_text(
        "ID,m1,m2\nanimal-1,0,1\nanimal-2,1,1\nanimal-3,2,0\n",
        encoding="utf-8",
    )

    def reject_eye(*_args, **_kwargs):
        raise AssertionError("diagonal ridge must not allocate a dense identity")

    monkeypatch.setattr(genomic.np, "eye", reject_eye)

    genomic.build_g_matrix_vanraden("geno", bending_val=0.01, block_size=2)
    genomic.build_d_matrix_vitezica(str(csv_path), bending_val=0.001)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (np.ones(3), "二维矩阵"),
        (np.ones((2, 3)), "方阵"),
        (np.empty((0, 0)), "不能为空矩阵"),
        (np.array([[1.0, np.nan], [np.nan, 1.0]]), "NaN 或无穷值"),
        (np.array([[1.0, np.inf], [np.inf, 1.0]]), "NaN 或无穷值"),
        (np.array([[1.0, 0.2], [0.3, 1.0]]), "不对称"),
    ],
)
def test_e_rejects_invalid_relationship_matrix_shapes_and_values(matrix, message):
    with pytest.raises(ValueError, match=message):
        genomic.build_e_matrix_hadamard(matrix)


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([["1", "0"], ["0", "1"]]),
        np.array([[1.0 + 0j, 0j], [0j, 1.0 + 0j]]),
    ],
)
def test_e_rejects_non_real_numeric_matrices(matrix):
    with pytest.raises(TypeError, match="实数数值"):
        genomic.build_e_matrix_hadamard(matrix)


def test_e_accepts_array_like_symmetric_real_input():
    observed = genomic.build_e_matrix_hadamard([[1.0, -0.25], [-0.25, 0.8]])

    np.testing.assert_allclose(observed, [[1.0, 0.0625], [0.0625, 0.64]])
