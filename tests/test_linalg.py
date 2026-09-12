import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import matrix_inverse as legacy_linalg
from qgmatrix import linalg

LEGACY_PUBLIC_FUNCTIONS = (
    "InverseResult",
    "invert_spd",
    "safe_inv_spd",
    "cg_solve",
    "pcg_solve",
    "jacobi_precond_from_diag",
    "residual_metrics",
    "relative_residual",
    "solution_error",
    "run_self_check",
)

PUBLIC_FUNCTIONS = (
    "InverseResult",
    "DEFAULT_MAX_INVERSE_RESIDUAL",
    "invert_spd",
    "safe_inv_spd",
    "cg_solve",
    "pcg_solve",
    "jacobi_precond_from_diag",
    "residual_metrics",
    "relative_residual",
    "solution_error",
    "run_self_check",
    "require_inverse_quality",
)


def test_strict_inverse_reports_cholesky_diagnostics():
    matrix = np.array([[2.0, 0.5], [0.5, 1.5]])

    result = linalg.invert_spd(matrix)

    assert isinstance(result, linalg.InverseResult)
    assert result.method == "cholesky"
    assert result.lambda_reg == 0.0
    assert result.fallback == "raise"
    assert result.fallback_used is False
    assert result.rank == 2
    assert result.residual_frobenius < 1e-14
    assert result.residual_max < 1e-14
    np.testing.assert_allclose(result.inverse, np.linalg.inv(matrix), rtol=1e-14)


def test_strict_inverse_diagnostics_use_regularized_matrix():
    matrix = np.array([[2.0, 0.5], [0.5, 1.5]])

    result = linalg.invert_spd(matrix, lambda_reg=0.25)

    assert result.lambda_reg == 0.25
    regularized = matrix + 0.25 * np.eye(2)
    np.testing.assert_allclose(regularized @ result.inverse, np.eye(2), atol=1e-14)


def test_strict_inverse_fails_fast_for_singular_matrix():
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])

    with pytest.raises(np.linalg.LinAlgError, match="fallback='pinv'"):
        linalg.invert_spd(singular)


def test_explicit_pinv_fallback_reports_rank_and_moore_penrose_solution():
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])

    result = linalg.invert_spd(singular, fallback="pinv")

    assert result.method == "pinv"
    assert result.fallback == "pinv"
    assert result.fallback_used is True
    assert result.rank == 1
    assert result.residual_frobenius == pytest.approx(1.0)
    np.testing.assert_allclose(
        singular @ result.inverse @ singular,
        singular,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        result.inverse @ singular @ result.inverse,
        result.inverse,
        atol=1e-14,
    )


def test_pinv_fallback_rebuilds_symmetrized_target_after_in_place_failure():
    matrix = np.array([[1.0, 1.0 + 4e-11], [1.0 - 4e-11, 1.0]])
    original = matrix.copy()

    result = linalg.invert_spd(
        matrix,
        fallback="pinv",
        symmetry_tol=1e-10,
    )

    symmetric_target = (matrix + matrix.T) * 0.5
    assert result.method == "pinv"
    assert result.rank == 1
    np.testing.assert_array_equal(matrix, original)
    np.testing.assert_allclose(
        result.inverse,
        np.linalg.pinv(symmetric_target),
        rtol=1e-14,
        atol=1e-14,
    )


def test_explicit_pinv_reuses_decomposition_rank(monkeypatch):
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])

    def reject_second_svd(*_args, **_kwargs):
        raise AssertionError("strict pinv must not run a second matrix_rank SVD")

    monkeypatch.setattr(linalg.np.linalg, "matrix_rank", reject_second_svd)

    result = linalg.invert_spd(singular, fallback="pinv")

    assert result.rank == 1


def test_inverse_residuals_do_not_allocate_a_dense_identity(monkeypatch):
    matrix = np.array([[2.0, 0.5], [0.5, 1.5]])
    inverse = np.linalg.inv(matrix)

    def reject_identity(*_args, **_kwargs):
        raise AssertionError("residual diagnostics must use blockwise diagonal edits")

    monkeypatch.setattr(linalg.np, "eye", reject_identity)

    frobenius, maximum = linalg._inverse_residuals(matrix, inverse)

    assert frobenius < 1e-14
    assert maximum < 1e-14


def test_cholesky_inverse_reuses_a_fortran_identity_rhs(monkeypatch):
    """The dense solve should not retain a second n-by-n RHS allocation."""

    original = linalg.scipy.linalg.cho_solve
    observed = {}

    def inspect_rhs(factor_and_lower, rhs, **kwargs):
        observed["fortran_contiguous"] = rhs.flags.f_contiguous
        observed["overwrite_b"] = kwargs.get("overwrite_b")
        result = original(factor_and_lower, rhs, **kwargs)
        observed["shares_memory"] = np.shares_memory(result, rhs)
        return result

    monkeypatch.setattr(linalg.scipy.linalg, "cho_solve", inspect_rhs)
    result = linalg.invert_spd(np.array([[2.0, 0.25], [0.25, 1.5]]))

    assert observed == {
        "fortran_contiguous": True,
        "overwrite_b": True,
        "shares_memory": True,
    }
    np.testing.assert_allclose(
        np.array([[2.0, 0.25], [0.25, 1.5]]) @ result.inverse,
        np.eye(2),
        atol=1e-14,
    )


def test_strict_cholesky_reuses_its_fortran_work_buffer_as_factor(monkeypatch):
    original = linalg.scipy.linalg.cho_factor
    observed = {}

    def inspect_factor(target, **kwargs):
        observed["fortran_contiguous"] = target.flags.f_contiguous
        observed["overwrite_a"] = kwargs.get("overwrite_a")
        factor, lower = original(target, **kwargs)
        observed["shares_memory"] = np.shares_memory(factor, target)
        return factor, lower

    monkeypatch.setattr(linalg.scipy.linalg, "cho_factor", inspect_factor)
    source = np.array([[2.0, 0.25], [0.25, 1.5]])

    result = linalg.invert_spd(source)

    assert observed == {
        "fortran_contiguous": True,
        "overwrite_a": True,
        "shares_memory": True,
    }
    np.testing.assert_allclose(source @ result.inverse, np.eye(2), atol=1e-14)


@pytest.mark.parametrize(
    ("entrypoint", "kwargs"),
    [
        (linalg.invert_spd, {"fallback": "pinv"}),
        (linalg.safe_inv_spd, {"lambda_reg": 0.0}),
    ],
)
def test_cholesky_success_reuses_work_buffer_when_pinv_fallback_is_allowed(
    monkeypatch,
    entrypoint,
    kwargs,
):
    original = linalg.scipy.linalg.cho_factor
    observed = {}

    def inspect_factor(target, **factor_kwargs):
        factor, lower = original(target, **factor_kwargs)
        observed["overwrite_a"] = factor_kwargs.get("overwrite_a")
        observed["shares_memory"] = np.shares_memory(factor, target)
        return factor, lower

    monkeypatch.setattr(linalg.scipy.linalg, "cho_factor", inspect_factor)

    result = entrypoint(np.array([[2.0, 0.25], [0.25, 1.5]]), **kwargs)
    inverse = result.inverse if isinstance(result, linalg.InverseResult) else result

    assert observed == {"overwrite_a": True, "shares_memory": True}
    np.testing.assert_allclose(
        np.array([[2.0, 0.25], [0.25, 1.5]]) @ inverse,
        np.eye(2),
        atol=1e-14,
    )


def test_legacy_inverse_keeps_ndarray_and_explicitly_uses_pinv_fallback():
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])

    inverse = linalg.safe_inv_spd(singular, lambda_reg=0.0)

    assert isinstance(inverse, np.ndarray)
    np.testing.assert_allclose(inverse, np.linalg.pinv(singular), atol=1e-14)


def test_legacy_inverse_keeps_default_regularization():
    matrix = np.array([[2.0, 0.5], [0.5, 1.5]])

    inverse = linalg.safe_inv_spd(matrix)

    expected = np.linalg.inv(matrix + 1e-4 * np.eye(2))
    np.testing.assert_allclose(inverse, expected, rtol=1e-14)


def test_legacy_inverse_skips_strict_residual_diagnostics(monkeypatch):
    matrix = np.array([[2.0, 0.5], [0.5, 1.5]])

    def reject_diagnostics(*_args, **_kwargs):
        raise AssertionError("legacy wrapper must not compute residual diagnostics")

    monkeypatch.setattr(linalg, "_inverse_residuals", reject_diagnostics)

    inverse = linalg.safe_inv_spd(matrix, lambda_reg=0.0)

    np.testing.assert_allclose(inverse, np.linalg.inv(matrix), rtol=1e-14)


def test_legacy_pinv_skips_extra_rank_computation(monkeypatch):
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])

    def reject_rank(*_args, **_kwargs):
        raise AssertionError("legacy wrapper must not compute matrix rank")

    monkeypatch.setattr(linalg.np.linalg, "matrix_rank", reject_rank)

    inverse = linalg.safe_inv_spd(singular, lambda_reg=0.0)

    np.testing.assert_allclose(inverse, np.linalg.pinv(singular), atol=1e-14)


@pytest.mark.parametrize(
    "invalid",
    [
        np.array([1.0, 2.0]),
        np.ones((2, 3)),
        np.ones((2, 2, 1)),
        np.empty((0, 0)),
    ],
)
def test_inverse_rejects_non_matrix_or_non_square_input(invalid):
    with pytest.raises(ValueError):
        linalg.invert_spd(invalid)
    with pytest.raises(ValueError):
        linalg.safe_inv_spd(invalid)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_inverse_rejects_non_finite_input(bad_value):
    matrix = np.array([[1.0, 0.0], [0.0, bad_value]])

    with pytest.raises(ValueError, match="finite values"):
        linalg.invert_spd(matrix)
    with pytest.raises(ValueError, match="finite values"):
        linalg.safe_inv_spd(matrix)


def test_inverse_rejects_non_symmetric_input_before_cholesky():
    matrix = np.array([[2.0, 100.0], [0.0, 2.0]])

    with pytest.raises(ValueError, match="symmetric"):
        linalg.invert_spd(matrix)
    with pytest.raises(ValueError, match="symmetric"):
        linalg.safe_inv_spd(matrix)


@pytest.mark.parametrize("lambda_reg", [-1.0, -np.inf, np.nan, np.inf])
def test_inverse_rejects_invalid_regularization(lambda_reg):
    matrix = np.eye(2)

    with pytest.raises(ValueError, match="lambda_reg"):
        linalg.invert_spd(matrix, lambda_reg=lambda_reg)
    with pytest.raises(ValueError, match="lambda_reg"):
        linalg.safe_inv_spd(matrix, lambda_reg=lambda_reg)


@pytest.mark.parametrize("entrypoint", [linalg.invert_spd, linalg.safe_inv_spd])
def test_inverse_rejects_boolean_regularization(entrypoint):
    with pytest.raises(TypeError, match="lambda_reg"):
        entrypoint(np.eye(2), lambda_reg=True)


@pytest.mark.parametrize("entrypoint", [linalg.invert_spd, linalg.safe_inv_spd])
def test_inverse_rejects_regularization_that_overflows_input_dtype(entrypoint):
    matrix = np.eye(2, dtype=np.float32)

    with pytest.raises(ValueError, match="too large"):
        entrypoint(matrix, lambda_reg=1e40)


def test_strict_inverse_uses_float64_output_for_tiny_float32_spd_matrix():
    matrix = np.eye(2, dtype=np.float32) * np.float32(1e-40)

    result = linalg.invert_spd(matrix)

    assert result.inverse.dtype == np.float64
    assert np.isfinite(result.inverse).all()
    assert np.isfinite(result.residual_frobenius)
    assert result.residual_frobenius < 1e-4


def test_strict_pinv_promotes_tiny_float32_matrix_before_svd():
    singular = np.ones((2, 2), dtype=np.float32) * np.float32(1e-40)

    result = linalg.invert_spd(singular, fallback="pinv")

    assert result.method == "pinv"
    assert result.inverse.dtype == np.float64
    assert np.isfinite(result.inverse).all()
    assert result.rank == 1


@pytest.mark.parametrize(
    "matrix",
    [
        np.eye(2, dtype=np.float32) * np.float32(1e-40),
        np.ones((2, 2), dtype=np.float32) * np.float32(1e-40),
    ],
)
def test_legacy_inverse_also_avoids_nonfinite_float32_output(matrix):
    inverse = linalg.safe_inv_spd(matrix, lambda_reg=0.0)

    assert inverse.dtype == np.float64
    assert np.isfinite(inverse).all()


def test_inverse_rejects_unknown_fallback():
    with pytest.raises(ValueError, match="fallback"):
        linalg.invert_spd(np.eye(2), fallback="silent")


def test_matrix_validation_uses_fixed_size_blocks(monkeypatch):
    limit = linalg._VALIDATION_BLOCK_SIZE
    matrix = np.eye(limit + 1)
    original_isfinite = linalg.np.isfinite
    original_allclose = linalg.np.allclose
    finite_shapes = []
    allclose_shapes = []

    def bounded_isfinite(value, *args, **kwargs):
        array = np.asarray(value)
        if array.ndim == 2:
            finite_shapes.append(array.shape)
            assert max(array.shape) <= limit
        return original_isfinite(value, *args, **kwargs)

    def bounded_allclose(left, right, *args, **kwargs):
        left_array = np.asarray(left)
        right_array = np.asarray(right)
        allclose_shapes.extend((left_array.shape, right_array.shape))
        assert max(left_array.shape) <= limit
        assert max(right_array.shape) <= limit
        return original_allclose(left, right, *args, **kwargs)

    monkeypatch.setattr(linalg.np, "isfinite", bounded_isfinite)
    monkeypatch.setattr(linalg.np, "allclose", bounded_allclose)

    validated, regularization = linalg._validated_symmetric_matrix(
        matrix,
        lambda_reg=0.0,
        symmetry_tol=1e-10,
    )

    np.testing.assert_array_equal(validated, matrix)
    assert regularization == 0.0
    assert len(finite_shapes) > 1
    assert len(allclose_shapes) > 2


def test_matrix_validation_preserves_validation_order_and_messages():
    with pytest.raises(
        ValueError,
        match=r"^mat must be two-dimensional; got ndim=1$",
    ):
        linalg._validated_symmetric_matrix(
            np.array(["not-a-matrix"]),
            lambda_reg=True,
            symmetry_tol=True,
        )

    with pytest.raises(
        TypeError,
        match=r"^lambda_reg must be a finite real number$",
    ):
        linalg._validated_symmetric_matrix(
            np.array([["not-numeric"]]),
            lambda_reg=True,
            symmetry_tol=True,
        )

    with pytest.raises(
        TypeError,
        match=r"^symmetry_tol must be a finite non-negative number$",
    ):
        linalg._validated_symmetric_matrix(
            np.array([["not-numeric"]]),
            lambda_reg=0.0,
            symmetry_tol=True,
        )


def test_matrix_validation_symmetrizes_a_copy_before_adding_ridge():
    matrix = np.array([[2.0, 0.5 + 5e-11], [0.5, 1.5]])
    original = matrix.copy()

    validated, regularization = linalg._validated_symmetric_matrix(
        matrix,
        lambda_reg=0.25,
        symmetry_tol=1e-10,
    )

    expected = np.array([[2.25, 0.5 + 2.5e-11], [0.5 + 2.5e-11, 1.75]])
    assert validated is not matrix
    np.testing.assert_array_equal(matrix, original)
    np.testing.assert_array_equal(validated, expected)
    assert regularization == 0.25


def test_original_self_check_passes(capsys):
    linalg.run_self_check()

    output = capsys.readouterr().out
    assert "Quantitative Genetics Matrix Toolkit 数值内核自检..." in output
    assert "[OK] 全部通过" in output


def test_zero_rhs_cg_reports_the_exact_zero_residual():
    b = np.zeros(3, dtype=np.float64)

    x, iterations, reported_residual = linalg.cg_solve(lambda value: value, b)

    np.testing.assert_array_equal(x, b)
    assert iterations == 0
    assert reported_residual == 0.0


def test_zero_rhs_pcg_reports_the_exact_zero_residual_without_preconditioning():
    b = np.zeros(3, dtype=np.float64)

    def unexpected_preconditioner(_residual):
        raise AssertionError("an initially converged solve needs no preconditioner")

    x, iterations, reported_residual = linalg.pcg_solve(
        lambda value: value,
        b,
        unexpected_preconditioner,
    )

    np.testing.assert_array_equal(x, b)
    assert iterations == 0
    assert reported_residual == 0.0


@pytest.mark.parametrize("solver", ["cg", "pcg"])
def test_iterative_solver_recomputes_true_residual_before_return(solver):
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    right_hand_side = np.array([1.0, 2.0])

    if solver == "cg":
        solution, _, reported = linalg.cg_solve(
            lambda value: matrix @ value,
            right_hand_side,
            tol=1e-12,
        )
    else:
        solution, _, reported = linalg.pcg_solve(
            lambda value: matrix @ value,
            right_hand_side,
            lambda residual: residual / np.diag(matrix),
            tol=1e-12,
        )

    observed = np.linalg.norm(matrix @ solution - right_hand_side) / np.linalg.norm(
        right_hand_side
    )
    assert reported == pytest.approx(observed, rel=0.0, abs=1e-16)


def test_legacy_module_reexports_package_functions():
    assert tuple(legacy_linalg.__all__) == LEGACY_PUBLIC_FUNCTIONS
    assert tuple(linalg.__all__) == PUBLIC_FUNCTIONS
    for name in LEGACY_PUBLIC_FUNCTIONS:
        assert getattr(legacy_linalg, name) is getattr(linalg, name)


def test_package_reexports_strict_inverse_api():
    import qgmatrix

    assert qgmatrix.InverseResult is linalg.InverseResult
    assert qgmatrix.invert_spd is linalg.invert_spd


def test_legacy_script_still_runs_self_check(capsys):
    script = Path(__file__).resolve().parents[1] / "matrix_inverse.py"

    runpy.run_path(str(script), run_name="__main__")

    output = capsys.readouterr().out
    assert "Quantitative Genetics Matrix Toolkit 数值内核自检..." in output
    assert "[OK] 全部通过" in output


def test_legacy_linalg_import_does_not_require_pandas():
    repository = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import sys

class BlockPandas(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pandas" or fullname.startswith("pandas."):
            raise ModuleNotFoundError("pandas intentionally unavailable")
        return None

sys.meta_path.insert(0, BlockPandas())
import matrix_inverse
from qgmatrix import linalg
assert matrix_inverse.safe_inv_spd is linalg.safe_inv_spd
assert matrix_inverse.InverseResult is linalg.InverseResult
assert matrix_inverse.invert_spd is linalg.invert_spd
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
