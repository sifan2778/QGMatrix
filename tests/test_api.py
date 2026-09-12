import json

import numpy as np
import pandas as pd
import pytest

import qgmatrix
import qgmatrix.api as api
import qgmatrix.genomic as genomic
import qgmatrix.io as matrix_io
from qgmatrix.provenance import artifact_fingerprint


def _pedigree():
    return pd.DataFrame(
        [
            ("1", "0", "0"),
            ("2", "0", "0"),
            ("3", "1", "2"),
            ("4", "1", "2"),
        ],
        columns=["ID", "Sire", "Dam"],
    )


def test_package_exports_the_stable_relationship_matrix_api():
    public_names = (
        "RelationshipMatrix",
        "build_a",
        "build_da",
        "build_dg",
        "build_e",
        "build_g",
        "build_h",
        "build_hd",
        "invert_matrix",
        "load_relationship_matrix",
    )

    for name in public_names:
        assert getattr(qgmatrix, name) is getattr(api, name)


def test_high_level_builders_form_an_end_to_end_labelled_chain(tmp_path):
    additive = api.build_a(_pedigree(), output_path=tmp_path / "A.npz")
    pedigree_dominance = api.build_da(_pedigree(), output_path=tmp_path / "DA.npz")
    genomic = api.RelationshipMatrix(
        np.array([[1.2, 0.2], [0.2, 1.1]]),
        ["3", "4"],
        kind="G",
        metadata={"bending_val": 0.01},
    )
    genomic_dominance = api.RelationshipMatrix(
        np.array([[1.1, 0.1], [0.1, 1.0]]),
        ["3", "4"],
        kind="D_G",
        metadata={"bending_val": 0.0},
    )

    epistatic = api.build_e(genomic, output_path=tmp_path / "E.npz")
    single_step = api.build_h(additive, genomic, output_path=tmp_path / "H.npz")
    single_step_dominance = api.build_hd(
        pedigree_dominance,
        genomic_dominance,
        output_path=tmp_path / "HD.npz",
    )

    assert [
        additive.kind,
        pedigree_dominance.kind,
        epistatic.kind,
        single_step.kind,
        single_step_dominance.kind,
    ] == ["A", "D_A", "E", "H", "H_D"]
    assert additive.ids == pedigree_dominance.ids == ["1", "2", "3", "4"]
    assert epistatic.ids == ["3", "4"]
    assert single_step.ids == single_step_dominance.ids == additive.ids
    np.testing.assert_allclose(epistatic.matrix, genomic.matrix * genomic.matrix)

    for filename, kind in (
        ("A.npz", "A"),
        ("DA.npz", "D_A"),
        ("E.npz", "E"),
        ("H.npz", "H"),
        ("HD.npz", "H_D"),
    ):
        restored = api.load_relationship_matrix(tmp_path / filename)
        assert restored.kind == kind
    restored_h = api.load_relationship_matrix(tmp_path / "H.npz")
    assert restored_h.metadata["sources"]["G"]["metadata"]["bending_val"] == 0.01
    restored_hd = api.load_relationship_matrix(tmp_path / "HD.npz")
    assert restored_hd.metadata["sources"]["D_G"]["metadata"]["bending_val"] == 0.0


def test_g_and_dg_wrappers_forward_options_and_can_write(monkeypatch, tmp_path):
    matrix = np.array([[1.0, 0.2], [0.2, 1.0]])
    ids = ["001", "NA"]
    calls = []

    def build_g(prefix, bending_val, block_size, *, _source_provenance=None):
        calls.append(("G", prefix, bending_val, block_size))
        return matrix, ids

    def build_dg(source, block_size, bending_val, *, _source_provenance=None):
        calls.append(("D_G", source, bending_val, block_size))
        return matrix, ids

    monkeypatch.setattr(api, "build_g_matrix_vanraden", build_g)
    monkeypatch.setattr(api, "build_d_matrix_vitezica", build_dg)

    genomic = api.build_g(
        tmp_path / "geno",
        bending_val=0.03,
        block_size=17,
        output_path=tmp_path / "G.npz",
    )
    dominance = api.build_dg(
        tmp_path / "geno.csv",
        block_size=19,
        bending_val=0.004,
        output_path=tmp_path / "DG.npz",
    )

    assert calls == [
        ("G", str(tmp_path / "geno"), 0.03, 17),
        ("D_G", str(tmp_path / "geno.csv"), 0.004, 19),
    ]
    assert genomic.kind == "G"
    assert dominance.kind == "D_G"
    assert api.load_relationship_matrix(tmp_path / "G.npz").kind == "G"
    assert api.load_relationship_matrix(tmp_path / "DG.npz").kind == "D_G"


def test_genotype_source_change_during_construction_is_rejected(monkeypatch, tmp_path):
    genotype = tmp_path / "genotypes.csv"
    genotype.write_text("ID,m1\na,0\n", encoding="utf-8")

    def build_dg(_source, _bending):
        genotype.write_text("ID,m1,m2\na,0,2\n", encoding="utf-8")
        return np.eye(1), ["a"], f"sha256:{'0' * 64}"

    monkeypatch.setattr(genomic, "_build_d_matrix_from_csv", build_dg)

    with pytest.raises(RuntimeError, match="构建期间发生变化"):
        genomic.build_d_matrix_vitezica(str(genotype))


@pytest.mark.parametrize("kind", ["A", "D_A", "G", "D_G", "E", "H", "H_D"])
@pytest.mark.parametrize("suffix", [".csv", ".npy", ".npz"])
def test_every_relationship_matrix_kind_has_a_round_trip_output(tmp_path, kind, suffix):
    artifact = api.RelationshipMatrix(
        np.array([[1.0, 0.25], [0.25, 1.2]]),
        ["001", "NA"],
        kind=kind,
        metadata={"test_kind": kind},
    )
    path = tmp_path / f"matrix{suffix}"

    assert artifact.save(path) == path
    restored = api.load_relationship_matrix(path, kind=kind)

    assert restored.kind == kind
    assert restored.ids == ["001", "NA"]
    np.testing.assert_allclose(restored.matrix, artifact.matrix)
    if suffix == ".npz":
        assert restored.metadata["test_kind"] == kind


def test_inverse_preserves_ids_diagnostics_and_npz_metadata(tmp_path):
    source = api.RelationshipMatrix(
        np.array([[2.0, 0.25], [0.25, 1.5]]),
        ["001", "NA"],
        kind="G",
        metadata={"bending_val": 0.01, "block_size": 2048},
    )
    path = tmp_path / "G_inverse.npz"

    inverse = api.invert_matrix(source, lambda_reg=0.1, output_path=path)
    restored = api.load_relationship_matrix(path)

    assert inverse.kind == restored.kind == "G_inverse"
    assert inverse.ids == restored.ids == source.ids
    assert inverse.diagnostics is not None
    assert restored.diagnostics is not None
    assert restored.diagnostics.method == inverse.diagnostics.method == "cholesky"
    assert restored.diagnostics.lambda_reg == pytest.approx(0.1)
    np.testing.assert_allclose(restored.matrix, inverse.matrix)
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
    assert metadata["matrix_kind"] == "G_inverse"
    assert metadata["source"]["matrix_kind"] == "G"
    assert metadata["source"]["metadata"] == {
        "bending_val": 0.01,
        "block_size": 2048,
    }
    assert metadata["source"]["matrix_fingerprint"].startswith("sha256:")
    assert metadata["inverse_method"] == "cholesky"


def test_npz_matrix_fingerprint_detects_content_tampering(tmp_path):
    path = tmp_path / "G.npz"
    api.RelationshipMatrix(
        np.array([[1.2, 0.1], [0.1, 1.1]]),
        ["a", "b"],
        kind="G",
    ).save(path)
    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["matrix"].copy()
        ids = archive["ids"].copy()
        metadata = archive["metadata"].copy()
    matrix[0, 0] += 0.1
    with path.open("wb") as archive_file:
        np.savez(
            archive_file,
            matrix=matrix,
            ids=ids,
            metadata=metadata,
        )

    with pytest.raises(ValueError, match="matrix_fingerprint.*不一致"):
        api.load_relationship_matrix(path)


def test_relationship_npz_load_hashes_the_dense_matrix_only_once(monkeypatch, tmp_path):
    path = tmp_path / "G.npz"
    api.RelationshipMatrix(np.eye(3), ["a", "b", "c"], kind="G").save(path)
    original = matrix_io.matrix_fingerprint
    calls = []

    def counted_fingerprint(matrix, ids, **kwargs):
        calls.append(matrix.shape)
        return original(matrix, ids, **kwargs)

    monkeypatch.setattr(matrix_io, "matrix_fingerprint", counted_fingerprint)
    monkeypatch.setattr(
        api,
        "matrix_fingerprint",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("high-level loader must reuse the verified IO identity")
        ),
    )

    restored = api.load_relationship_matrix(path)

    assert restored.kind == "G"
    assert calls == [(3, 3)]


def test_relationship_save_reuses_its_just_verified_dense_identity(
    monkeypatch, tmp_path
):
    artifact = api.RelationshipMatrix(np.eye(3), ["a", "b", "c"], kind="G")
    original = api.matrix_fingerprint
    calls = []

    def counted_fingerprint(matrix, ids, **kwargs):
        calls.append(matrix.shape)
        return original(matrix, ids, **kwargs)

    monkeypatch.setattr(api, "matrix_fingerprint", counted_fingerprint)
    monkeypatch.setattr(
        matrix_io,
        "matrix_fingerprint",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("serializer must reuse the integrity-seal identity")
        ),
    )

    artifact.save(tmp_path / "G.npz")

    assert calls == [(3, 3)]


def test_expensive_build_and_inverse_reject_output_format_before_numerics(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        api,
        "build_g_matrix_vanraden",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("unsupported output must fail before G construction")
        ),
    )
    with pytest.raises(ValueError, match="不支持的矩阵文件格式"):
        api.build_g("missing", output_path=tmp_path / "G.txt")

    source = api.RelationshipMatrix(np.eye(2), ["a", "b"], kind="A")
    monkeypatch.setattr(
        api,
        "invert_spd",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("unsupported output must fail before factorization")
        ),
    )
    with pytest.raises(ValueError, match="不支持的矩阵文件格式"):
        source.inverse(output_path=tmp_path / "A_inverse.txt")


@pytest.mark.parametrize("rank", [1.9, 1])
def test_npz_exact_inverse_rejects_invalid_rank_diagnostics(tmp_path, rank):
    path = tmp_path / "G_inverse.npz"
    api.RelationshipMatrix(
        np.array([[1.2, 0.1], [0.1, 1.1]]),
        ["a", "b"],
        kind="G",
    ).inverse(output_path=path)
    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["matrix"].copy()
        ids = archive["ids"].copy()
        metadata = json.loads(str(archive["metadata"].item()))
    metadata["rank"] = rank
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

    with pytest.raises(ValueError, match="rank"):
        api.load_relationship_matrix(path)


@pytest.mark.parametrize("suffix", [".csv", ".npy", ".npz"])
def test_inverse_of_every_kind_can_be_written(tmp_path, suffix):
    for kind in ("A", "D_A", "G", "D_G", "E", "H", "H_D"):
        source = api.RelationshipMatrix(
            np.array([[2.0, 0.1], [0.1, 1.5]]),
            ["a", "b"],
            kind=kind,
        )
        output = tmp_path / f"{kind}_inverse{suffix}"

        result = source.inverse(output_path=output)

        restored = api.load_relationship_matrix(output, kind=result.kind)
        assert restored.ids == source.ids
        np.testing.assert_allclose(restored.matrix, result.matrix)


@pytest.mark.parametrize(
    ("builder", "wrong_kind", "message"),
    [
        (lambda matrix: api.build_e(matrix), "A", "G artifact"),
        (
            lambda matrix: api.build_h(
                matrix,
                api.RelationshipMatrix(np.eye(1), ["a"], kind="G"),
            ),
            "D_A",
            "A artifact",
        ),
        (
            lambda matrix: api.build_hd(
                api.RelationshipMatrix(np.eye(1), ["a"], kind="D_A"),
                matrix,
            ),
            "G",
            "D_G artifact",
        ),
    ],
)
def test_composed_builders_reject_semantically_wrong_artifacts(
    builder, wrong_kind, message
):
    wrong = api.RelationshipMatrix(np.eye(1), ["a"], kind=wrong_kind)

    with pytest.raises(ValueError, match=message):
        builder(wrong)


def test_raw_matrix_inputs_require_ids_and_legacy_tuples_remain_convenient():
    matrix = np.array([[1.0, 0.2], [0.2, 1.0]])

    with pytest.raises(ValueError, match="必须同时提供 IDs"):
        api.build_e(matrix)

    result = api.build_e((matrix, ["a", "b"]))
    assert result.ids == ["a", "b"]


def test_relationship_matrix_rejects_empty_kind():
    with pytest.raises(ValueError, match="kind 必须是非空字符串"):
        api.RelationshipMatrix(np.eye(1), ["a"], kind="  ")


def test_relationship_matrix_integrity_seal_covers_kind_and_nested_metadata(tmp_path):
    metadata_mutated = api.RelationshipMatrix(
        np.eye(1),
        ["a"],
        kind="G",
        metadata={"source": {"method": "VanRaden1"}},
    )
    metadata_mutated.metadata["source"]["method"] = "forged"
    with pytest.raises(ValueError, match="changed after"):
        metadata_mutated.save(tmp_path / "metadata-mutated.npz")

    kind_mutated = api.RelationshipMatrix(np.eye(1), ["a"], kind="G")
    kind_mutated.kind = "A"
    with pytest.raises(ValueError, match="changed after"):
        kind_mutated.save(tmp_path / "kind-mutated.npz")


def test_npz_kind_cannot_be_silently_relabelled(tmp_path):
    path = tmp_path / "G.npz"
    api.RelationshipMatrix(np.eye(1), ["a"], kind="G").save(path)

    with pytest.raises(ValueError, match="不一致"):
        api.load_relationship_matrix(path, kind="A")


def test_partial_inverse_diagnostics_are_not_silently_ignored(tmp_path):
    path = tmp_path / "broken_inverse.npz"
    qgmatrix.save_matrix(
        np.eye(1),
        ["a"],
        path,
        matrix_name="A_inverse",
        metadata={"inverse_method": "cholesky"},
    )

    with pytest.raises(ValueError, match="逆矩阵诊断字段不完整"):
        api.load_relationship_matrix(path)
