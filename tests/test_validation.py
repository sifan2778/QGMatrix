import numpy as np
import pytest

from qgmatrix import normalize_ids, validate_relationship_matrix, validation


def test_validate_relationship_matrix_normalizes_ids_without_copying_matrix():
    matrix = np.array([[1.0, 0.25], [0.25, 1.0]])

    validated, ids = validate_relationship_matrix(matrix, [1, "002"], matrix_name="A")

    assert validated is matrix
    assert ids == ["1", "002"]


@pytest.mark.parametrize(
    ("matrix", "ids", "exception", "message"),
    [
        (np.ones(2), ["a", "b"], ValueError, "二维"),
        (np.ones((2, 3)), ["a", "b"], ValueError, "方阵"),
        (np.empty((0, 0)), [], ValueError, "不能为空"),
        (np.eye(2), ["a"], ValueError, "ID 数量"),
        (
            np.array([[1.0, np.inf], [np.inf, 1.0]]),
            ["a", "b"],
            ValueError,
            "无穷",
        ),
        (
            np.array([[1.0, 0.1], [0.2, 1.0]]),
            ["a", "b"],
            ValueError,
            "不对称",
        ),
        (
            np.array([["1", "0"], ["0", "1"]]),
            ["a", "b"],
            TypeError,
            "实数数值",
        ),
    ],
)
def test_validate_relationship_matrix_rejects_invalid_contract(
    matrix, ids, exception, message
):
    with pytest.raises(exception, match=message):
        validate_relationship_matrix(matrix, ids, matrix_name="G")


def test_symmetry_check_uses_a_documented_numerical_tolerance():
    matrix = np.array([[1.0, 0.25], [0.25 + 1e-9, 1.0]])

    validated, _ = validate_relationship_matrix(matrix, ["a", "b"])

    assert validated is matrix


def test_normalize_ids_rejects_mixed_type_collision():
    with pytest.raises(ValueError, match="'1'"):
        normalize_ids([1, "1"], matrix_name="H")


def test_normalize_ids_strips_whitespace_before_collision_check():
    with pytest.raises(ValueError, match="'animal'"):
        normalize_ids(["animal", " animal "], matrix_name="H")


def test_normalize_ids_rejects_empty_identifiers():
    with pytest.raises(ValueError, match="不能为空"):
        normalize_ids(["animal", "  "], matrix_name="H")


def test_normalize_ids_decodes_utf8_bytes_before_collision_check():
    with pytest.raises(ValueError, match="'001'"):
        normalize_ids([b"001", "001"], matrix_name="H")


@pytest.mark.parametrize("missing_id", [None, np.nan, np.inf, -np.inf])
def test_normalize_ids_rejects_non_text_missing_values(missing_id):
    with pytest.raises(ValueError, match="缺失值或无穷值"):
        normalize_ids(["animal", missing_id], matrix_name="H")


@pytest.mark.parametrize("scalar_ids", ["animal-1", b"animal-1", 7])
def test_normalize_ids_rejects_scalar_instead_of_id_sequence(scalar_ids):
    with pytest.raises(TypeError, match="必须是一维序列"):
        normalize_ids(scalar_ids, matrix_name="G")


def test_normalize_ids_rejects_pandas_nullable_missing_scalars():
    pd = pytest.importorskip("pandas")

    for missing_id in (pd.NA, pd.NaT):
        with pytest.raises(ValueError, match="不能是缺失值"):
            normalize_ids(["animal-1", missing_id], matrix_name="G")


def test_symmetry_validation_uses_bounded_blocks(monkeypatch):
    matrix = np.eye(validation._VALIDATION_BLOCK_SIZE + 1)
    observed_shapes = []
    original_allclose = validation.np.allclose

    def recording_allclose(left, right, **kwargs):
        observed_shapes.append(left.shape)
        return original_allclose(left, right, **kwargs)

    monkeypatch.setattr(validation.np, "allclose", recording_allclose)

    validate_relationship_matrix(matrix, [str(index) for index in range(len(matrix))])

    assert len(observed_shapes) > 1
    assert max(rows * columns for rows, columns in observed_shapes) <= (
        validation._VALIDATION_BLOCK_SIZE**2
    )


@pytest.mark.parametrize(
    ("keyword", "value", "exception"),
    [
        ("symmetry_rtol", -1.0, ValueError),
        ("symmetry_atol", np.inf, ValueError),
        ("symmetry_atol", "small", TypeError),
        ("symmetry_rtol", True, TypeError),
        ("symmetry_atol", 1 + 0j, TypeError),
    ],
)
def test_validate_relationship_matrix_rejects_invalid_symmetry_tolerance(
    keyword, value, exception
):
    with pytest.raises(exception, match=keyword):
        validate_relationship_matrix(np.eye(1), ["a"], **{keyword: value})
