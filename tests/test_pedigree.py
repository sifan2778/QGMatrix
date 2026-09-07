import sys

import numpy as np
import pandas as pd
import pytest

from hpmatrix import (
    build_a,
    build_a_matrix_tabular,
    build_d_matrix_from_pedigree,
    build_da,
    load_pedigree,
    renumber_pedigree,
)


def test_four_individual_full_sib_pedigree_matches_golden_matrices(tmp_path):
    pedigree_path = tmp_path / "pedigree.txt"
    pedigree_path.write_text(
        "1 0 0\n2 0 0\n3 1 2\n4 1 2\n",
        encoding="utf-8",
    )

    pedigree = renumber_pedigree(load_pedigree(pedigree_path))
    additive, additive_ids = build_a_matrix_tabular(pedigree)
    dominance, dominance_ids = build_d_matrix_from_pedigree(pedigree.copy())

    expected_additive = np.array(
        [
            [1.0, 0.0, 0.5, 0.5],
            [0.0, 1.0, 0.5, 0.5],
            [0.5, 0.5, 1.0, 0.5],
            [0.5, 0.5, 0.5, 1.0],
        ]
    )
    expected_dominance = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.25],
            [0.0, 0.0, 0.25, 1.0],
        ]
    )

    assert additive_ids == ["1", "2", "3", "4"]
    assert dominance_ids == additive_ids
    np.testing.assert_array_equal(additive, expected_additive)
    np.testing.assert_array_equal(dominance, expected_dominance)


def test_renumber_completes_missing_parents_and_sorts_ids_as_strings(tmp_path):
    pedigree_path = tmp_path / "pedigree.txt"
    pedigree_path.write_text("3 10 2\n20 0 0\n", encoding="utf-8")

    ordered = renumber_pedigree(load_pedigree(pedigree_path))

    assert ordered["ID"].tolist() == ["10", "2", "20", "3"]
    assert ordered["Generation"].tolist() == [1, 1, 1, 2]

    by_id = ordered.set_index("ID")
    assert by_id.loc["10", ["Sire", "Dam"]].tolist() == ["0", "0"]
    assert by_id.loc["2", ["Sire", "Dam"]].tolist() == ["0", "0"]
    assert by_id.loc["3", ["Sire", "Dam"]].tolist() == ["10", "2"]


@pytest.mark.parametrize("invalid_id", [0, 0.0, "0", " -9 ", None])
def test_renumber_rejects_zero_or_missing_individual_ids(invalid_id):
    pedigree = pd.DataFrame({"ID": [invalid_id], "Sire": ["0"], "Dam": ["0"]})

    with pytest.raises(ValueError, match="个体 ID 不能为 0 或缺失"):
        renumber_pedigree(pedigree)


def test_load_pedigree_rejects_known_header_row(tmp_path):
    pedigree_path = tmp_path / "pedigree-with-header.txt"
    pedigree_path.write_text("index sir dam\n1 0 0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="检测到系谱表头"):
        load_pedigree(pedigree_path)


def test_load_pedigree_rejects_empty_or_too_narrow_input(tmp_path):
    pedigree_path = tmp_path / "pedigree-too-narrow.txt"
    pedigree_path.write_text("1 0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="至少包含"):
        load_pedigree(pedigree_path)


@pytest.mark.parametrize("reader", [load_pedigree, build_a, build_da])
def test_pedigree_api_preserves_missing_file_error_for_library_callers(
    tmp_path, reader
):
    missing_path = tmp_path / "missing-pedigree.txt"

    with pytest.raises(FileNotFoundError) as error:
        reader(missing_path)

    assert error.value.filename == str(missing_path)


def test_renumber_rejects_empty_pedigree():
    pedigree = pd.DataFrame(columns=["ID", "Sire", "Dam"])

    with pytest.raises(ValueError, match="不能为空"):
        renumber_pedigree(pedigree)


def test_renumber_rejects_ids_duplicated_after_normalization():
    pedigree = pd.DataFrame({"ID": [1, " 1 "], "Sire": [0, 0], "Dam": [0, 0]})

    with pytest.raises(ValueError, match="规范化后必须唯一.*'1'"):
        renumber_pedigree(pedigree)


@pytest.mark.parametrize("parent_column", ["Sire", "Dam"])
def test_renumber_rejects_self_parent(parent_column):
    pedigree = pd.DataFrame({"ID": ["animal"], "Sire": ["0"], "Dam": ["0"]})
    pedigree.loc[0, parent_column] = "animal"

    with pytest.raises(ValueError, match=f"自身登记为 {parent_column}"):
        renumber_pedigree(pedigree)


@pytest.mark.parametrize(
    "records",
    [
        [("1", "2", "0"), ("2", "1", "0")],
        [("1", "3", "0"), ("2", "1", "0"), ("3", "2", "0")],
    ],
)
def test_renumber_rejects_parent_cycles(records):
    pedigree = pd.DataFrame(records, columns=["ID", "Sire", "Dam"])

    with pytest.raises(ValueError, match="存在亲子环"):
        renumber_pedigree(pedigree)


def test_renumber_handles_a_deep_pedigree_without_recursion_side_effects():
    pedigree_size = 3_000
    records = [("1", "0", "0")]
    records.extend(
        (str(index), str(index - 1), "0") for index in range(2, pedigree_size + 1)
    )
    pedigree = pd.DataFrame(
        reversed(records),
        columns=["ID", "Sire", "Dam"],
    )
    recursion_limit = sys.getrecursionlimit()

    ordered = renumber_pedigree(pedigree)

    assert sys.getrecursionlimit() == recursion_limit
    assert ordered["ID"].tolist() == [
        str(index) for index in range(1, pedigree_size + 1)
    ]
    assert ordered["Generation"].tolist() == list(range(1, pedigree_size + 1))


@pytest.mark.parametrize(
    "builder", [build_a_matrix_tabular, build_d_matrix_from_pedigree]
)
@pytest.mark.parametrize(
    ("pedigree", "message"),
    [
        (
            pd.DataFrame({"ID": [1, " 1 "], "Sire": [0, 0], "Dam": [0, 0]}),
            "规范化后必须唯一",
        ),
        (
            pd.DataFrame({"ID": ["2"], "Sire": ["1"], "Dam": ["0"]}),
            "不在 ID 列中",
        ),
        (
            pd.DataFrame({"ID": ["2", "1"], "Sire": ["1", "0"], "Dam": ["0", "0"]}),
            "必须位于子代之前",
        ),
    ],
)
def test_matrix_builders_reject_invalid_ordering_contract(builder, pedigree, message):
    with pytest.raises(ValueError, match=message):
        builder(pedigree)


def test_d_matrix_builder_does_not_modify_the_callers_dataframe():
    pedigree = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "Sire": [0, 0, 1],
            "Dam": [0, 0, 2],
            "Generation": [1, 1, 2],
        }
    )
    original = pedigree.copy(deep=True)

    dominance, ids = build_d_matrix_from_pedigree(pedigree)

    pd.testing.assert_frame_equal(pedigree, original)
    assert ids == ["1", "2", "3"]
    assert dominance.shape == (3, 3)
