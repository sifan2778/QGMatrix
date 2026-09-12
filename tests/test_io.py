import json

import numpy as np
import pytest

from qgmatrix import io as matrix_io
from qgmatrix import load_matrix_metadata, load_matrix_with_ids, save_matrix
from qgmatrix.api import load_relationship_matrix
from qgmatrix.provenance import (
    UNVERIFIED_PROVENANCE_STATUS,
    VERIFIED_PROVENANCE_STATUS,
    is_sha256_fingerprint,
    matrix_fingerprint,
)


def test_npy_matrix_and_ids_round_trip(tmp_path):
    matrix = np.array([[1.0, 0.125], [0.125, 1.25]], dtype=np.float64)
    ids = ["001", "animal-B"]
    matrix_path = tmp_path / "relationship.npy"

    save_matrix(matrix, ids, str(matrix_path))
    restored, restored_ids = load_matrix_with_ids(
        str(matrix_path), matrix_name="relationship"
    )

    assert (tmp_path / "relationship_ids.npy").is_file()
    assert restored_ids == ids
    assert restored.dtype == matrix.dtype
    np.testing.assert_array_equal(restored, matrix)


def test_csv_matrix_and_ids_round_trip(tmp_path):
    matrix = np.array([[1.0, -0.25], [-0.25, 0.75]], dtype=np.float64)
    ids = ["001", "02"]
    matrix_path = tmp_path / "relationship.csv"

    save_matrix(matrix, ids, str(matrix_path))
    restored, restored_ids = load_matrix_with_ids(
        str(matrix_path), matrix_name="relationship"
    )

    assert restored_ids == ids
    np.testing.assert_allclose(restored, matrix, rtol=0.0, atol=0.0)


def test_npz_matrix_ids_and_metadata_round_trip(tmp_path):
    matrix = np.array([[1.0, 0.375], [0.375, 0.875]], dtype=np.float32)
    ids = ["001", "animal-B"]
    matrix_path = tmp_path / "relationship.npz"

    save_matrix(
        matrix,
        ids,
        str(matrix_path),
        matrix_name="G",
        metadata={"method": "VanRaden-1", "marker_count": 42},
    )
    restored, restored_ids = load_matrix_with_ids(str(matrix_path), matrix_name="G")

    assert restored_ids == ids
    assert restored.dtype == matrix.dtype
    np.testing.assert_array_equal(restored, matrix)
    with np.load(matrix_path, allow_pickle=False) as archive:
        assert set(archive.files) == {"matrix", "ids", "metadata"}
        assert archive["ids"].tolist() == ids
        metadata = json.loads(archive["metadata"].item())
    assert is_sha256_fingerprint(metadata["matrix_fingerprint"])
    assert is_sha256_fingerprint(metadata["artifact_fingerprint"])
    assert metadata["provenance_status"] == UNVERIFIED_PROVENANCE_STATUS
    assert {
        key: value
        for key, value in metadata.items()
        if key
        not in {
            "artifact_fingerprint",
            "matrix_fingerprint",
            "provenance_status",
        }
    } == {
        "format": "Quantitative Genetics Matrix Toolkit",
        "format_version": 1,
        "marker_count": 42,
        "matrix_kind": "G",
        "matrix_name": "G",
        "method": "VanRaden-1",
    }
    assert load_matrix_metadata(str(matrix_path)) == metadata


def test_matrix_fingerprint_preserves_integer_precision_and_dtype():
    ids = ["a", "b"]
    integer_matrix = np.diag(np.array([2**53, 2**53 + 2], dtype=np.int64))
    changed_matrix = integer_matrix.copy()
    changed_matrix[0, 0] += 1

    assert matrix_fingerprint(integer_matrix, ids) != matrix_fingerprint(
        changed_matrix, ids
    )
    assert matrix_fingerprint(integer_matrix, ids) != matrix_fingerprint(
        integer_matrix.astype(np.float64), ids
    )
    assert matrix_fingerprint(integer_matrix, ids) == matrix_fingerprint(
        integer_matrix.astype(integer_matrix.dtype.newbyteorder(">")),
        ids,
    )

    order = [1, 0]
    reordered_ids = [ids[index] for index in order]
    assert matrix_fingerprint(
        integer_matrix,
        reordered_ids,
        indices=order,
    ) == matrix_fingerprint(
        integer_matrix[np.ix_(order, order)],
        reordered_ids,
    )


def test_qgmatrix_matrix_fingerprint_protocol_known_vector():
    matrix = np.array([[1.0, 0.25], [0.25, 1.5]], dtype=np.float64)

    assert matrix_fingerprint(matrix, ["001", "animal-B"]) == (
        "sha256:c3e45617a1cc5c1f684ad6db6dcbbae9cceca96a3f1383b0a84f075455a65ae3"
    )


def test_npz_integer_fingerprint_rejects_change_hidden_by_float64_cast(tmp_path):
    path = tmp_path / "integer-matrix.npz"
    matrix = np.diag(np.array([2**53, 2**53 + 2], dtype=np.int64))
    save_matrix(matrix, ["a", "b"], str(path), matrix_name="A")

    with np.load(path, allow_pickle=False) as archive:
        ids = archive["ids"]
        metadata = archive["metadata"]
    tampered = matrix.copy()
    tampered[0, 0] += 1
    with path.open("wb") as archive_file:
        np.savez(
            archive_file,
            matrix=tampered,
            ids=ids,
            metadata=metadata,
        )

    with pytest.raises(ValueError, match="matrix_fingerprint.*不一致"):
        load_matrix_with_ids(str(path), matrix_name="A")
    with pytest.raises(ValueError, match="matrix_fingerprint.*不一致"):
        load_relationship_matrix(path)


@pytest.mark.parametrize(
    "metadata",
    [
        {"format": "another-tool"},
        {"format_version": 2},
        {"format_version": True},
        {"matrix_name": "G"},
        {"matrix_kind": "G"},
    ],
)
def test_npz_save_rejects_conflicting_reserved_metadata(tmp_path, metadata):
    path = tmp_path / "conflicting.npz"

    with pytest.raises(ValueError, match="format_version|冲突"):
        save_matrix(
            np.eye(1),
            ["a"],
            str(path),
            matrix_name="A",
            metadata=metadata,
        )

    assert not path.exists()


def test_npz_save_accepts_matching_reserved_metadata(tmp_path):
    path = tmp_path / "matching.npz"
    metadata = {
        "format": "Quantitative Genetics Matrix Toolkit",
        "format_version": 1,
        "matrix_name": "A",
        "matrix_kind": "A",
        "method": "tabular",
    }

    save_matrix(np.eye(1), ["a"], str(path), matrix_name="A", metadata=metadata)

    restored = load_matrix_metadata(str(path))
    assert restored["provenance_status"] == UNVERIFIED_PROVENANCE_STATUS
    assert is_sha256_fingerprint(restored["matrix_fingerprint"])
    assert is_sha256_fingerprint(restored["artifact_fingerprint"])
    assert {
        key: value
        for key, value in restored.items()
        if key
        not in {
            "artifact_fingerprint",
            "matrix_fingerprint",
            "provenance_status",
        }
    } == metadata


def test_public_low_level_save_cannot_claim_verified_provenance(tmp_path):
    path = tmp_path / "user-supplied.npz"

    save_matrix(
        np.eye(1),
        ["a"],
        str(path),
        matrix_name="A",
        metadata={"provenance_status": VERIFIED_PROVENANCE_STATUS},
    )

    metadata = load_matrix_metadata(str(path))
    artifact = load_relationship_matrix(path)
    assert metadata["provenance_status"] == UNVERIFIED_PROVENANCE_STATUS
    assert artifact._provenance_verified is False


@pytest.mark.parametrize("matrix_name", [None, 1, "", "   "])
def test_npz_save_rejects_invalid_actual_matrix_name(tmp_path, matrix_name):
    path = tmp_path / "invalid-name.npz"

    with pytest.raises(ValueError, match="matrix_name 必须是非空字符串"):
        save_matrix(np.eye(1), ["a"], str(path), matrix_name=matrix_name)

    assert not path.exists()


@pytest.mark.parametrize("extension", [".csv", ".npy"])
def test_legacy_formats_report_no_embedded_metadata(tmp_path, extension):
    path = tmp_path / f"relationship{extension}"
    save_matrix(np.eye(1), ["a"], str(path))

    assert load_matrix_metadata(str(path)) == {}


def test_third_party_npz_without_metadata_remains_supported(tmp_path):
    path = tmp_path / "third-party.npz"
    np.savez(path, matrix=np.eye(1), ids=np.array(["a"]))

    matrix, ids = load_matrix_with_ids(str(path), matrix_name="A")

    np.testing.assert_array_equal(matrix, np.eye(1))
    assert ids == ["a"]
    assert load_matrix_metadata(str(path)) == {}


@pytest.mark.parametrize(
    "serialized",
    [np.array("{"), np.array("[]"), np.array(["{}"])],
)
def test_metadata_loader_rejects_malformed_npz_metadata(tmp_path, serialized):
    path = tmp_path / "malformed.npz"
    np.savez(path, matrix=np.eye(1), ids=np.array(["a"]), metadata=serialized)

    with pytest.raises(ValueError, match="metadata"):
        load_matrix_metadata(str(path))


@pytest.mark.parametrize(
    "metadata",
    [
        {"format": "another-tool", "format_version": 1},
        {"format": "Quantitative Genetics Matrix Toolkit", "format_version": 2},
        {"format": "Quantitative Genetics Matrix Toolkit", "format_version": True},
    ],
)
def test_metadata_loader_rejects_unknown_format_or_version(tmp_path, metadata):
    path = tmp_path / "unsupported.npz"
    np.savez(
        path,
        matrix=np.eye(1),
        ids=np.array(["a"]),
        metadata=np.array(json.dumps(metadata)),
    )

    with pytest.raises(ValueError, match="format"):
        load_matrix_metadata(str(path))


def test_pre_0_2_npz_brand_is_rejected_by_all_metadata_aware_loaders(tmp_path):
    path = tmp_path / "pre-0.2.npz"
    retired_format = "".join(("HP", "matrix"))
    metadata = {"format": retired_format, "format_version": 1}
    np.savez(
        path,
        matrix=np.eye(1),
        ids=np.array(["a"]),
        metadata=np.array(json.dumps(metadata)),
    )

    for loader in (
        load_matrix_metadata,
        load_matrix_with_ids,
        load_relationship_matrix,
    ):
        with pytest.raises(ValueError, match="format"):
            loader(path)

    output_path = tmp_path / "must-not-write.npz"
    with pytest.raises(ValueError, match="冲突"):
        save_matrix(
            np.eye(1),
            ["a"],
            str(output_path),
            matrix_name="A",
            metadata=metadata,
        )
    assert not output_path.exists()


@pytest.mark.parametrize(
    ("identity", "message"),
    [
        ({"matrix_name": "A", "matrix_kind": "G"}, "相互矛盾"),
        ({"matrix_name": "", "matrix_kind": ""}, "matrix_name.*非空字符串"),
        ({"matrix_name": 1, "matrix_kind": "A"}, "matrix_name.*非空字符串"),
        ({"matrix_name": "A", "matrix_kind": None}, "matrix_kind.*非空字符串"),
    ],
)
def test_metadata_loader_rejects_invalid_matrix_identity(tmp_path, identity, message):
    path = tmp_path / "invalid-identity.npz"
    metadata = {
        "format": "Quantitative Genetics Matrix Toolkit",
        "format_version": 1,
        **identity,
    }
    np.savez(
        path,
        matrix=np.eye(1),
        ids=np.array(["a"]),
        metadata=np.array(json.dumps(metadata)),
    )

    with pytest.raises(ValueError, match=message):
        load_matrix_metadata(str(path))


@pytest.mark.parametrize("extension", [".CSV", ".NPY", ".NPZ"])
def test_format_suffixes_are_case_insensitive_without_renaming_files(
    tmp_path, extension
):
    matrix = np.array([[1.0, 0.125], [0.125, 1.0]])
    path = tmp_path / f"relationship{extension}"

    save_matrix(matrix, ["01", "02"], str(path))
    restored, ids = load_matrix_with_ids(str(path))

    assert path.is_file()
    assert ids == ["01", "02"]
    np.testing.assert_array_equal(restored, matrix)


def test_csv_reader_preserves_ids_that_look_like_missing_values(tmp_path):
    matrix_path = tmp_path / "relationship.csv"
    matrix_path.write_text(",NA,null\nNA,1.0,0.25\nnull,0.25,1.0\n", encoding="utf-8")

    restored, restored_ids = load_matrix_with_ids(str(matrix_path))

    assert restored_ids == ["NA", "null"]
    np.testing.assert_array_equal(restored, np.array([[1.0, 0.25], [0.25, 1.0]]))


def test_csv_reader_only_forces_the_id_column_to_text(tmp_path, monkeypatch):
    matrix_path = tmp_path / "relationship.csv"
    matrix_path.write_text(",001,02\n001,1.0,0.25\n02,0.25,1.0\n", encoding="utf-8")
    original_read_csv = matrix_io.pd.read_csv

    def checked_read_csv(*args, **kwargs):
        assert "dtype" not in kwargs
        assert 0 in kwargs["converters"]
        frame = original_read_csv(*args, **kwargs)
        assert all(np.issubdtype(dtype, np.number) for dtype in frame.dtypes.iloc[1:])
        return frame

    monkeypatch.setattr(matrix_io.pd, "read_csv", checked_read_csv)

    restored, ids = load_matrix_with_ids(str(matrix_path))

    assert ids == ["001", "02"]
    np.testing.assert_array_equal(restored, np.array([[1.0, 0.25], [0.25, 1.0]]))


def test_csv_reader_rejects_different_row_and_column_order(tmp_path):
    matrix_path = tmp_path / "misaligned.csv"
    matrix_path.write_text(
        ",animal-B,animal-A\nanimal-A,1.0,0.0\nanimal-B,0.0,1.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="行列标签必须相同且顺序一致"):
        load_matrix_with_ids(str(matrix_path), matrix_name="G")


def test_csv_reader_rejects_duplicate_labels(tmp_path):
    matrix_path = tmp_path / "duplicate.csv"
    matrix_path.write_text(
        ",animal-A,animal-A\nanimal-A,1.0,0.0\nanimal-A.1,0.0,1.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="不唯一"):
        load_matrix_with_ids(str(matrix_path), matrix_name="G")


def test_npy_reader_validates_the_id_sidecar(tmp_path):
    matrix_path = tmp_path / "relationship.npy"
    np.save(matrix_path, np.eye(2))
    np.save(tmp_path / "relationship_ids.npy", [1, "1"])

    with pytest.raises(ValueError, match="字符串规范化后不唯一"):
        load_matrix_with_ids(str(matrix_path), matrix_name="A")


def test_npz_reader_rejects_missing_required_arrays(tmp_path):
    matrix_path = tmp_path / "incomplete.npz"
    np.savez(matrix_path, matrix=np.eye(2))

    with pytest.raises(ValueError, match="缺少必需数组: ids"):
        load_matrix_with_ids(str(matrix_path), matrix_name="H")


@pytest.mark.parametrize("extension", [".npy", ".npz"])
def test_binary_readers_reject_nested_id_arrays(tmp_path, extension):
    matrix_path = tmp_path / f"nested{extension}"
    if extension == ".npy":
        np.save(matrix_path, np.eye(2))
        np.save(tmp_path / "nested_ids.npy", np.array([["a"], ["b"]]))
    else:
        np.savez(matrix_path, matrix=np.eye(2), ids=np.array([["a"], ["b"]]))

    with pytest.raises(ValueError, match="IDs 数组必须是一维"):
        load_matrix_with_ids(str(matrix_path))


def test_npy_reader_decodes_legacy_utf8_byte_ids(tmp_path):
    matrix_path = tmp_path / "relationship.npy"
    np.save(matrix_path, np.eye(2))
    np.save(tmp_path / "relationship_ids.npy", np.array([b"001", b"animal-B"]))

    _, ids = load_matrix_with_ids(str(matrix_path), matrix_name="A")

    assert ids == ["001", "animal-B"]


@pytest.mark.parametrize("extension", [".csv", ".npy", ".npz"])
def test_save_matrix_rejects_invalid_relationship_matrix(tmp_path, extension):
    path = tmp_path / f"bad{extension}"
    with pytest.raises(ValueError, match="不对称"):
        save_matrix(
            np.array([[1.0, 0.2], [0.0, 1.0]]),
            ["a", "b"],
            str(path),
        )

    assert not path.exists()


@pytest.mark.parametrize("operation", ["load", "save"])
def test_unknown_extension_fails_fast_instead_of_falling_back_to_csv(
    tmp_path, operation
):
    path = tmp_path / "relationship.txt"
    path.write_text(",a\na,1.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="不支持的矩阵文件格式.*\\.txt"):
        if operation == "load":
            load_matrix_with_ids(str(path))
        else:
            save_matrix(np.eye(1), ["a"], str(path))


@pytest.mark.parametrize("extension", [".csv", ".npy"])
def test_metadata_is_rejected_for_legacy_formats(tmp_path, extension):
    path = tmp_path / f"relationship{extension}"

    with pytest.raises(ValueError, match="metadata 仅支持.*NPZ"):
        save_matrix(np.eye(1), ["a"], str(path), metadata={"source": "test"})

    assert not path.exists()


def test_npz_rejects_non_json_metadata_before_creating_file(tmp_path):
    path = tmp_path / "relationship.npz"

    with pytest.raises(TypeError, match="序列化为 JSON"):
        save_matrix(np.eye(1), ["a"], str(path), metadata={"bad": {1, 2}})

    assert not path.exists()


@pytest.mark.parametrize("extension", [".csv", ".npy", ".npz"])
def test_save_rejects_nested_ids_for_every_format(tmp_path, extension):
    path = tmp_path / f"relationship{extension}"

    with pytest.raises(ValueError, match="一维标量序列"):
        save_matrix(np.eye(2), [["a"], ["b"]], str(path))

    assert not path.exists()
