"""Contract tests for the source-aware dense inverse builders.

These tests intentionally exercise the public API and CLI boundary rather than
the lower-level kernels covered by the focused inverse test modules.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

import qgmatrix.api as api
import qgmatrix.cli as cli
from qgmatrix.provenance import artifact_fingerprint, matrix_definition_policy


def _pedigree() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("1", "0", "0"),
            ("2", "0", "0"),
            ("3", "1", "2"),
            ("4", "1", "2"),
        ],
        columns=["ID", "Sire", "Dam"],
    )


def _genotypes(path) -> None:
    pd.DataFrame(
        {
            "ID": ["3", "4", "5", "6"],
            "m1": [0, 1, 2, 1],
            "m2": [2, 1, 0, 1],
            "m3": [0, 2, 1, 1],
            "m4": [1, 0, 1, 2],
        }
    ).to_csv(path, index=False)


def _genomic_pair() -> api.RelationshipMatrix:
    return api.RelationshipMatrix(
        np.array([[1.4, 0.15], [0.15, 1.2]]),
        ["3", "4"],
        kind="G",
    )


def _dominance_pair() -> api.RelationshipMatrix:
    return api.RelationshipMatrix(
        np.array([[1.3, 0.1], [0.1, 1.1]]),
        ["3", "4"],
        kind="D_G",
    )


def _rewrite_npz_metadata(path, mutate) -> None:
    """Tamper semantic metadata while keeping the integrity envelope coherent."""

    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["matrix"].copy()
        ids = archive["ids"].copy()
        metadata = json.loads(str(archive["metadata"].item()))
    mutate(metadata)
    metadata["artifact_fingerprint"] = artifact_fingerprint(
        metadata["matrix_fingerprint"],
        metadata["matrix_kind"],
        metadata,
    )
    with path.open("wb") as archive_file:
        np.savez(
            archive_file,
            matrix=matrix,
            ids=ids,
            metadata=np.asarray(json.dumps(metadata), dtype=np.str_),
        )


def test_a_and_da_inverse_public_builders_match_dense_inverse():
    pedigree = _pedigree()
    additive = api.build_a(pedigree)
    dominance = api.build_da(pedigree)

    additive_inverse = api.build_a_inverse(pedigree)
    dominance_inverse = api.build_da_inverse(pedigree, inverse_method="cholesky")

    assert additive_inverse.kind == "A_inverse"
    assert dominance_inverse.kind == "D_A_inverse"
    assert additive_inverse.ids == dominance_inverse.ids == additive.ids
    np.testing.assert_allclose(additive_inverse.matrix, np.linalg.inv(additive.matrix))
    np.testing.assert_allclose(
        dominance_inverse.matrix, np.linalg.inv(dominance.matrix), rtol=1e-12
    )


def test_dg_inverse_csv_matches_public_dg_builder_and_numpy(tmp_path):
    genotype = tmp_path / "genotypes.csv"
    _genotypes(genotype)

    source = api.build_dg(genotype, bending_val=0.2)
    result = api.build_dg_inverse(
        genotype,
        bending_val=0.2,
        inverse_method="cholesky",
        output_path=tmp_path / "DG_inverse.npz",
    )

    assert result.kind == "D_G_inverse"
    assert result.ids == source.ids
    np.testing.assert_allclose(result.matrix, np.linalg.inv(source.matrix), rtol=1e-11)
    assert result.metadata["selected_inverse_method"] == "cholesky"


@pytest.mark.parametrize(
    ("builder", "source_kind", "expected_kind"),
    [
        ("a", "A", "A_inverse"),
        ("da", "D_A", "D_A_inverse"),
    ],
)
def test_pedigree_specialized_inverse_npz_round_trip(
    tmp_path, builder, source_kind, expected_kind
):
    pedigree = _pedigree()
    source = getattr(api, f"build_{builder}")(pedigree)
    inverse = getattr(api, f"build_{builder}_inverse")(
        pedigree,
        **({"inverse_method": "cholesky"} if builder == "da" else {}),
    )
    path = tmp_path / f"{expected_kind}.npz"
    inverse.save(path)
    restored = api.load_relationship_matrix(path)

    assert source.kind == source_kind
    assert restored.kind == expected_kind
    assert restored.ids == inverse.ids
    np.testing.assert_allclose(restored.matrix, inverse.matrix)
    assert restored.diagnostics is not None
    assert restored.diagnostics.method == inverse.diagnostics.method


def test_dg_and_single_step_inverse_npz_round_trip(tmp_path):
    genotype = tmp_path / "genotypes.csv"
    _genotypes(genotype)
    api.build_dg(genotype, bending_val=0.2)
    dg_inverse = api.build_dg_inverse(
        genotype, bending_val=0.2, inverse_method="cholesky"
    )
    dg_path = tmp_path / "DG_inverse.npz"
    dg_inverse.save(dg_path)
    restored_dg = api.load_relationship_matrix(dg_path)
    assert restored_dg.kind == "D_G_inverse"
    assert restored_dg.diagnostics.method == "cholesky"
    np.testing.assert_allclose(restored_dg.matrix, dg_inverse.matrix)

    additive = api.build_a(_pedigree())
    genomic = _genomic_pair()
    direct_h = api.build_h_inverse(additive, genomic, tau=0.9, omega=0.7)
    h_path = tmp_path / "H_inverse.npz"
    direct_h.save(h_path)
    restored_h = api.load_relationship_matrix(h_path)
    assert restored_h.kind == "H_inverse"
    assert restored_h.diagnostics is not None
    assert restored_h.metadata["inverse_diagnostics_scope"] == "components"
    np.testing.assert_allclose(restored_h.matrix, direct_h.matrix)

    dominance = api.build_da(_pedigree())
    direct_hd = api.build_hd_inverse(dominance, _dominance_pair())
    hd_path = tmp_path / "HD_inverse.npz"
    direct_hd.save(hd_path)
    restored_hd = api.load_relationship_matrix(hd_path)
    assert restored_hd.kind == "H_D_inverse"
    assert restored_hd.diagnostics is not None
    np.testing.assert_allclose(restored_hd.matrix, direct_hd.matrix)


def test_specialized_npz_diagnostics_are_semantically_validated(tmp_path):
    additive_inverse = api.build_a_inverse(_pedigree())
    bad_additive = tmp_path / "bad_A_inverse.npz"
    additive_inverse.save(bad_additive)
    _rewrite_npz_metadata(
        bad_additive,
        lambda metadata: metadata["direct_diagnostics"].update(method="cholesky"),
    )
    with pytest.raises(ValueError, match="method 必须是 henderson"):
        api.load_relationship_matrix(bad_additive)

    direct_h = api.build_h_inverse(api.build_a(_pedigree()), _genomic_pair())
    bad_h = tmp_path / "bad_H_inverse.npz"
    direct_h.save(bad_h)
    _rewrite_npz_metadata(
        bad_h,
        lambda metadata: metadata["component_diagnostics"]["genomic_inverse"].update(
            method="pinv"
        ),
    )
    with pytest.raises(ValueError, match="single-step 分量 method 无效"):
        api.load_relationship_matrix(bad_h)


def test_specialized_artifact_rejects_runtime_metadata_mutation(tmp_path):
    artifact = api.build_a_inverse(_pedigree())
    artifact.metadata["direct_diagnostics"]["method"] = "cholesky"

    with pytest.raises(ValueError, match="changed after"):
        artifact.save(tmp_path / "mutated.npz")


def test_single_step_inverse_builders_match_inverse_of_canonical_matrix():
    additive = api.build_a(_pedigree())
    genomic = _genomic_pair()
    direct_h = api.build_h_inverse(additive, genomic, tau=0.9, omega=0.7)
    canonical_h = api.build_h(additive, genomic, tau=0.9, omega=0.7)
    np.testing.assert_allclose(
        direct_h.matrix, np.linalg.inv(canonical_h.matrix), rtol=1e-11
    )

    dominance = api.build_da(_pedigree())
    genomic_dominance = _dominance_pair()
    direct_hd = api.build_hd_inverse(dominance, genomic_dominance, tau=0.8, omega=0.6)
    canonical_hd = api.build_hd(dominance, genomic_dominance, tau=0.8, omega=0.6)
    np.testing.assert_allclose(
        direct_hd.matrix, np.linalg.inv(canonical_hd.matrix), rtol=1e-11
    )


def test_h_inverse_tau_zero_skips_a_singular_genomic_component():
    additive = api.build_a(_pedigree())
    singular_genomic = api.RelationshipMatrix(
        np.ones((2, 2)),
        ["3", "4"],
        kind="G",
    )

    direct = api.build_h_inverse(
        additive,
        singular_genomic,
        tau=0.0,
        omega=0.5,
        genomic_inverse=object(),
    )
    canonical = api.build_h(
        additive,
        singular_genomic,
        tau=0.0,
        omega=0.5,
    )

    assert direct.diagnostics.genomic_inverse.method == "unused"
    np.testing.assert_allclose(
        direct.matrix, np.linalg.inv(canonical.matrix), rtol=1e-11
    )


@pytest.mark.parametrize(("tau", "omega"), [(0.0, 0.5), (0.7, 0.4)])
def test_h_and_direct_inverse_share_tolerance_symmetrization_target(tau, omega):
    additive = api.RelationshipMatrix(
        np.array(
            [
                [1.0, 1.0 - 1e-8],
                [1.0 - 1e-8 + 8e-11, 1.0],
            ]
        ),
        ["a", "b"],
        kind="A",
    )
    genomic = api.RelationshipMatrix(np.eye(2), ["a", "b"], kind="G")

    canonical = api.build_h(additive, genomic, tau=tau, omega=omega)
    direct = api.build_h_inverse(
        additive,
        genomic,
        tau=tau,
        omega=omega,
        max_residual=1e-6,
    )

    residual = canonical.matrix @ direct.matrix - np.eye(2)
    assert np.max(np.abs(residual)) < 1e-7
    np.testing.assert_allclose(
        direct.matrix,
        np.linalg.inv(canonical.matrix),
        rtol=1e-7,
        atol=1e-7,
    )


def test_h_inverse_omega_zero_skips_the_pedigree_subset_inverse():
    additive = api.build_a(_pedigree())
    genomic = _genomic_pair()

    direct = api.build_h_inverse(
        additive,
        genomic,
        tau=0.9,
        omega=0.0,
        additive_subset_inverse=object(),
    )
    canonical = api.build_h(additive, genomic, tau=0.9, omega=0.0)

    assert direct.diagnostics.base_subset_inverse.method == "unused"
    np.testing.assert_allclose(
        direct.matrix,
        np.linalg.inv(canonical.matrix),
        rtol=1e-11,
    )


def test_h_inverse_rejects_unreliable_component_inverse_residuals():
    ids = [str(index) for index in range(10)]
    additive = api.RelationshipMatrix(np.eye(10), ids, kind="A")
    row, column = np.indices((10, 10))
    genomic = api.RelationshipMatrix(1.0 / (row + column + 1.0), ids, kind="G")

    with pytest.raises(np.linalg.LinAlgError, match="residual quality gate"):
        api.build_h_inverse(additive, genomic)

    relaxed = api.build_h_inverse(additive, genomic, max_residual=1.0)
    assert relaxed.metadata["max_residual"] == 1.0
    assert relaxed.diagnostics.genomic_inverse.residual_max > 1e-8


def test_h_inverse_reuses_typed_a_and_g_inverse_products():
    pedigree = _pedigree()
    additive = api.build_a(pedigree)
    additive_inverse = api.build_a_inverse(pedigree)
    genomic = _genomic_pair()
    genomic_inverse = genomic.inverse()

    result = api.build_h_inverse(
        additive,
        genomic,
        additive_inverse=additive_inverse,
        genomic_inverse=genomic_inverse,
    )

    assert result.diagnostics.base_inverse.method == "henderson"
    assert result.diagnostics.genomic_inverse.method == "cholesky"
    np.testing.assert_allclose(
        result.matrix,
        np.linalg.inv(api.build_h(additive, genomic).matrix),
        rtol=1e-11,
    )


def test_h_inverse_rejects_regularized_or_mismatched_component_products():
    additive = api.build_a(_pedigree())
    genomic = _genomic_pair()

    with pytest.raises(ValueError, match="canonical"):
        api.build_h_inverse(
            additive,
            genomic,
            genomic_inverse=genomic.inverse(lambda_reg=0.1),
        )

    mismatched = api.RelationshipMatrix(
        np.linalg.inv(genomic.matrix),
        genomic.ids,
        kind="G_inverse",
        metadata={
            "source": {
                "matrix_kind": "G",
                "metadata": {"method": "VanRaden1", "bending_val": 0.2},
            }
        },
    )
    labelled_genomic = api.RelationshipMatrix(
        genomic.matrix,
        genomic.ids,
        kind="G",
        metadata={"method": "VanRaden1", "bending_val": 0.1},
    )
    with pytest.raises(ValueError, match="bending_val 不一致"):
        api.build_h_inverse(
            additive,
            labelled_genomic,
            genomic_inverse=mismatched,
        )


def test_h_inverse_rejects_same_ids_from_a_different_pedigree():
    pedigree = _pedigree()
    different = pedigree.copy()
    different.loc[different["ID"] == "4", ["Sire", "Dam"]] = ["2", "3"]
    additive = api.build_a(pedigree)
    wrong_inverse = api.build_a_inverse(different)

    with pytest.raises(ValueError, match="source_data_fingerprint 不一致"):
        api.build_h_inverse(
            additive,
            _genomic_pair(),
            additive_inverse=wrong_inverse,
        )


def test_h_inverse_requires_explicit_trust_for_raw_precomputed_inverse():
    additive = api.build_a(_pedigree())
    raw_inverse = np.linalg.inv(additive.matrix)

    with pytest.raises(ValueError, match="trust_provided_inverses=True"):
        api.build_h_inverse(
            additive,
            _genomic_pair(),
            additive_inverse=raw_inverse,
        )

    trusted = api.build_h_inverse(
        additive,
        _genomic_pair(),
        additive_inverse=raw_inverse,
        trust_provided_inverses=True,
    )
    np.testing.assert_allclose(
        trusted.matrix,
        np.linalg.inv(api.build_h(additive, _genomic_pair()).matrix),
        rtol=1e-11,
    )


def test_h_inverse_verifies_precomputed_a22_source_matrix():
    additive = api.build_a(_pedigree())
    ids = ["3", "4"]
    wrong_subset = api.RelationshipMatrix(
        additive.matrix[np.ix_([2, 3], [2, 3])] + np.eye(2) * 0.1,
        ids,
        kind="A22",
    ).inverse()

    with pytest.raises(ValueError, match="矩阵来源指纹"):
        api.build_h_inverse(
            additive,
            _genomic_pair(),
            additive_subset_inverse=wrong_subset,
        )


def test_h_inverse_rejects_mutated_source_and_inverse_artifacts():
    additive = api.build_a(_pedigree())
    additive.matrix[0, 0] += 0.1
    with pytest.raises(ValueError, match="changed after"):
        api.build_h_inverse(additive, _genomic_pair())

    fresh_additive = api.build_a(_pedigree())
    additive_inverse = api.build_a_inverse(_pedigree())
    additive_inverse.matrix[0, 0] += 0.1
    with pytest.raises(ValueError, match="changed after"):
        api.build_h_inverse(
            fresh_additive,
            _genomic_pair(),
            additive_inverse=additive_inverse,
        )


def test_h_inverse_accepts_a_verified_inverse_after_source_reordering():
    additive = api.build_a(_pedigree())
    genomic = _genomic_pair()
    genomic_inverse = genomic.inverse()
    order = [1, 0]
    reordered = api.RelationshipMatrix(
        genomic.matrix[np.ix_(order, order)],
        [genomic.ids[index] for index in order],
        kind="G",
    )

    direct = api.build_h_inverse(
        additive,
        reordered,
        genomic_inverse=genomic_inverse,
    )
    canonical = api.build_h(additive, reordered)

    np.testing.assert_allclose(
        direct.matrix,
        np.linalg.inv(canonical.matrix),
        rtol=1e-11,
    )


def test_h_inverse_rejects_malformed_recorded_ids_even_when_recipe_matches(tmp_path):
    construction = {
        "method": "VanRaden1",
        "definition_policy": matrix_definition_policy("G"),
        "bending_val": 0.1,
        "source_data_fingerprint": "sha256:" + "1" * 64,
        "source_factor_fingerprint": "sha256:" + "2" * 64,
    }
    genomic = api.RelationshipMatrix(
        np.array([[1.4, 0.15], [0.15, 1.2]]),
        ["3", "4"],
        kind="G",
        metadata=construction,
        _provenance_verified=True,
    )
    inverse_path = tmp_path / "G_inverse.npz"
    genomic.inverse(output_path=inverse_path)
    _rewrite_npz_metadata(
        inverse_path,
        lambda metadata: metadata["source"].update(ids=["3", "3"]),
    )
    malformed_inverse = api.load_relationship_matrix(inverse_path)
    reordered = api.RelationshipMatrix(
        genomic.matrix[np.ix_([1, 0], [1, 0])],
        ["4", "3"],
        kind="G",
        metadata=construction,
        _provenance_verified=True,
    )

    with pytest.raises(ValueError, match="矩阵来源指纹"):
        api.build_h_inverse(
            api.build_a(_pedigree()),
            reordered,
            genomic_inverse=malformed_inverse,
        )


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: api.build_dg_inverse("missing.csv", inverse_method="bad"), ValueError),
        (lambda: api.build_da_inverse(_pedigree(), inverse_method="bad"), ValueError),
        (
            lambda: api.build_h_inverse(
                api.build_a(_pedigree()),
                api.RelationshipMatrix(np.eye(2), ["x", "y"], kind="G"),
            ),
            ValueError,
        ),
    ],
)
def test_specialized_builders_reject_invalid_parameters(call, error):
    with pytest.raises(error):
        call()


@pytest.mark.parametrize(
    ("command", "args", "kind"),
    [
        (
            "build_A_inverse",
            lambda pedigree, output: [
                "build_A_inverse",
                "--pedigree",
                str(pedigree),
                "--out",
                str(output),
            ],
            "A_inverse",
        ),
        (
            "build_DA_inverse",
            lambda pedigree, output: [
                "build_DA_inverse",
                "--pedigree",
                str(pedigree),
                "--out",
                str(output),
            ],
            "D_A_inverse",
        ),
    ],
)
def test_new_pedigree_inverse_cli_commands_smoke(
    monkeypatch, tmp_path, command, args, kind
):
    pedigree = tmp_path / "pedigree.txt"
    _pedigree().to_csv(pedigree, sep=" ", header=False, index=False)
    output = tmp_path / f"{command}.npz"
    monkeypatch.setattr(sys, "argv", ["qgmatrix", *args(pedigree, output)])
    cli.main()
    result = api.load_relationship_matrix(output)
    assert result.kind == kind
    assert result.matrix.shape == (4, 4)


def test_new_dg_inverse_cli_csv_smoke(tmp_path, monkeypatch):
    genotype = tmp_path / "genotypes.csv"
    _genotypes(genotype)
    output = tmp_path / "DG_inverse.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qgmatrix",
            "build_DG_inverse",
            "--genotype",
            str(genotype),
            "--bending",
            "0.2",
            "--method",
            "cholesky",
            "--out",
            str(output),
        ],
    )
    cli.main()
    result = api.load_relationship_matrix(output)
    assert result.kind == "D_G_inverse"
    assert result.ids == ["3", "4", "5", "6"]


def test_new_h_inverse_cli_smoke(tmp_path, monkeypatch):
    pedigree = tmp_path / "pedigree.txt"
    _pedigree().to_csv(pedigree, sep=" ", header=False, index=False)
    additive_path = tmp_path / "A.npz"
    additive_inverse_path = tmp_path / "A_inverse.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qgmatrix",
            "build_A",
            "--pedigree",
            str(pedigree),
            "--out",
            str(additive_path),
        ],
    )
    cli.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qgmatrix",
            "build_A_inverse",
            "--pedigree",
            str(pedigree),
            "--out",
            str(additive_inverse_path),
        ],
    )
    cli.main()

    additive = api.load_relationship_matrix(additive_path)
    genomic = _genomic_pair()
    genomic_path = tmp_path / "G.npz"
    genomic_inverse_path = tmp_path / "G_inverse.npz"
    output = tmp_path / "H_inverse.npz"
    genomic.save(genomic_path)
    genomic.inverse(output_path=genomic_inverse_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qgmatrix",
            "build_H_inverse",
            "--amatrix",
            str(additive_path),
            "--gmatrix",
            str(genomic_path),
            "--ainverse",
            str(additive_inverse_path),
            "--ginverse",
            str(genomic_inverse_path),
            "--tau",
            "0.9",
            "--omega",
            "0.7",
            "--out",
            str(output),
        ],
    )
    cli.main()

    result = api.load_relationship_matrix(output)
    expected = api.build_h(additive, genomic, tau=0.9, omega=0.7)
    assert result.kind == "H_inverse"
    assert result.ids == additive.ids
    np.testing.assert_allclose(
        result.matrix, np.linalg.inv(expected.matrix), rtol=1e-11
    )


def test_new_hd_inverse_cli_smoke(tmp_path, monkeypatch):
    pedigree = tmp_path / "pedigree.txt"
    _pedigree().to_csv(pedigree, sep=" ", header=False, index=False)
    pedigree_path = tmp_path / "D_A.npz"
    pedigree_inverse_path = tmp_path / "D_A_inverse.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qgmatrix",
            "build_DA",
            "--pedigree",
            str(pedigree),
            "--out",
            str(pedigree_path),
        ],
    )
    cli.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qgmatrix",
            "build_DA_inverse",
            "--pedigree",
            str(pedigree),
            "--method",
            "cholesky",
            "--out",
            str(pedigree_inverse_path),
        ],
    )
    cli.main()

    pedigree_dominance = api.load_relationship_matrix(pedigree_path)
    genomic_dominance = _dominance_pair()
    genomic_path = tmp_path / "D_G.npz"
    genomic_inverse_path = tmp_path / "D_G_inverse.npz"
    output = tmp_path / "H_D_inverse.npz"
    genomic_dominance.save(genomic_path)
    genomic_dominance.inverse(output_path=genomic_inverse_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qgmatrix",
            "build_HD_inverse",
            "--damatrix",
            str(pedigree_path),
            "--dgmatrix",
            str(genomic_path),
            "--dainverse",
            str(pedigree_inverse_path),
            "--dginverse",
            str(genomic_inverse_path),
            "--tau",
            "0.8",
            "--omega",
            "0.6",
            "--out",
            str(output),
        ],
    )
    cli.main()

    result = api.load_relationship_matrix(output)
    expected = api.build_hd(
        pedigree_dominance,
        genomic_dominance,
        tau=0.8,
        omega=0.6,
    )
    assert result.kind == "H_D_inverse"
    assert result.ids == pedigree_dominance.ids
    np.testing.assert_allclose(
        result.matrix, np.linalg.inv(expected.matrix), rtol=1e-11
    )
