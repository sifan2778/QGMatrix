"""Dense inversion, CG/PCG solvers, and numerical diagnostics for Quantitative Genetics Matrix Toolkit.

``invert_spd`` is the strict public numerical kernel: it validates the matrix,
requires an explicit pseudo-inverse fallback, and reports rank and residuals.
``safe_inv_spd`` preserves the historical regularization/fallback contract for
legacy callers.  The repository tests are the reproducible source of current
correctness claims; older cluster measurements are retained only as historical
context in ``README.md`` and ``docs/maintenance-audit.md``.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg
from scipy.linalg.blas import dsyrk

from ._branding import PRODUCT_NAME

FallbackStrategy = Literal["raise", "pinv"]
InverseMethod = Literal["cholesky", "woodbury", "pinv"]
_VALIDATION_BLOCK_SIZE = 512
DEFAULT_MAX_INVERSE_RESIDUAL = 1e-8


@dataclass(frozen=True)
class InverseResult:
    """Structured diagnostics shared by Quantitative Genetics Matrix Toolkit inverse kernels.

    ``residual_frobenius`` and ``residual_max`` describe
    ``(matrix + lambda_reg * I) @ inverse - I``.  A rank-deficient pseudo-
    inverse therefore has a non-zero identity residual even when it satisfies
    the Moore-Penrose identities.  Genomic Woodbury callers retain the source
    G bending separately and use ``lambda_reg`` only for the additional ridge
    requested at inversion time.
    """

    inverse: np.ndarray
    method: InverseMethod
    lambda_reg: float
    fallback: FallbackStrategy
    fallback_used: bool
    rank: int
    residual_frobenius: float
    residual_max: float


__all__ = [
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
]


def _validated_max_inverse_residual(value: float) -> float:
    """Return a finite positive identity-residual quality threshold."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError("max_residual must be a finite positive real number")
    try:
        tolerance = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("max_residual must be a finite positive real number") from exc
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("max_residual must be finite and greater than zero")
    return tolerance


def require_inverse_quality(
    diagnostics: InverseResult,
    dimension: int,
    max_residual: float = DEFAULT_MAX_INVERSE_RESIDUAL,
    *,
    matrix_name: str = "matrix",
) -> float:
    """Reject an unreliable exact inverse using measured identity residuals.

    The threshold is applied both to the maximum elementwise identity residual
    and to the Frobenius residual normalized by ``sqrt(n)``.  The validated
    threshold is returned so callers can record it in artifact metadata.
    """

    tolerance = _validated_max_inverse_residual(max_residual)
    if isinstance(dimension, (bool, np.bool_)) or not isinstance(
        dimension,
        (int, np.integer),
    ):
        raise TypeError("dimension must be a positive integer")
    normalized_dimension = int(dimension)
    if normalized_dimension <= 0:
        raise ValueError("dimension must be a positive integer")
    normalized_frobenius = diagnostics.residual_frobenius / np.sqrt(
        normalized_dimension
    )
    if diagnostics.residual_max <= tolerance and normalized_frobenius <= tolerance:
        return tolerance
    raise np.linalg.LinAlgError(
        f"{matrix_name} inverse failed the residual quality gate: "
        f"residual_max={diagnostics.residual_max:.6e}, "
        f"residual_frobenius/sqrt(n)={normalized_frobenius:.6e}, "
        f"max_residual={tolerance:.6e}. Improve source conditioning or add "
        "appropriate regularization; relax max_residual only after reviewing "
        "numerical diagnostics. Single-precision source matrices commonly need "
        "a reviewed threshold around 1e-6; the strict default is not relaxed "
        "automatically."
    )


def _gram_accumulate_upper(accumulator: np.ndarray, block: np.ndarray) -> None:
    """Accumulate ``block @ block.T`` into an F-order upper triangle in place.

    ``dsyrk`` evaluates one symmetric rank-k update at half the flops and
    memory traffic of the general ``np.dot(block, block.T)`` gemm, touching
    only the stored upper triangle.  Passing the C-order block as its
    Fortran-order transpose view (``trans=1``) avoids any buffer copy.
    Accumulation order matches the previous per-block gemm loop, so results
    agree to the usual floating-point reduction tolerance.
    """

    if (
        block.shape[0] != accumulator.shape[0]
        or accumulator.shape[0] != accumulator.shape[1]
    ):
        raise ValueError("gram 累积器必须是 n x n，块必须是 n x b")
    contiguous = np.ascontiguousarray(block, dtype=np.float64)
    dsyrk(
        alpha=1.0,
        a=contiguous.T,
        trans=1,
        beta=1.0,
        c=accumulator,
        lower=0,
        overwrite_c=1,
    )


def _mirror_upper_triangle(upper: np.ndarray) -> np.ndarray:
    """Return the full symmetric C-order matrix stored in one triangle."""

    triangular = np.triu(np.asarray(upper))
    return triangular + np.triu(triangular, 1).T


# Dense Cholesky/pseudo-inverse kernels.  Current guarantees are exercised by
# tests/test_linalg.py; historical cluster evidence is documented separately.


def _validated_regularization(lambda_reg: float) -> float:
    """Return a finite, non-negative diagonal regularization value."""
    if isinstance(lambda_reg, (bool, np.bool_)):
        raise TypeError("lambda_reg must be a finite real number")
    try:
        regularization = float(lambda_reg)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("lambda_reg must be a finite real number") from exc
    if not np.isfinite(regularization):
        raise ValueError("lambda_reg must be finite")
    if regularization < 0:
        raise ValueError("lambda_reg must be non-negative")
    return regularization


def _validated_symmetry_tolerance(symmetry_tol: float) -> float:
    """Return a finite, non-negative absolute symmetry tolerance."""
    if isinstance(symmetry_tol, (bool, np.bool_)):
        raise TypeError("symmetry_tol must be a finite non-negative number")
    try:
        tolerance = float(symmetry_tol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("symmetry_tol must be a finite non-negative number") from exc
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("symmetry_tol must be finite and non-negative")
    return tolerance


def _validated_matrix_array(mat: np.ndarray) -> np.ndarray:
    """Return an array after validating matrix shape and real-valuedness."""
    array = np.asarray(mat)
    if array.ndim != 2:
        raise ValueError(f"mat must be two-dimensional; got ndim={array.ndim}")
    if array.shape[0] != array.shape[1]:
        raise ValueError(f"mat must be square; got shape={array.shape}")
    if array.shape[0] == 0:
        raise ValueError("mat must be non-empty")
    if np.iscomplexobj(array):
        raise TypeError("mat must contain real values")
    return array


def _matrix_work_copy(array: np.ndarray) -> np.ndarray:
    """Return an owned floating-point work buffer for a validated array."""
    try:
        dtype = np.result_type(array.dtype, np.float32)
    except TypeError as exc:
        raise TypeError("mat must contain real numeric values") from exc
    if not np.issubdtype(dtype, np.floating):
        dtype = np.dtype(np.float64)
    try:
        # Own one output buffer so tolerance-level symmetrization and diagonal
        # regularization never mutate the caller's matrix.
        # LAPACK factors column-major arrays in place.  Owning a Fortran-order
        # buffer lets the strict Cholesky path reuse this allocation as its
        # factor instead of retaining a second n-by-n copy.
        return np.array(array, dtype=dtype, copy=True, order="F")
    except (TypeError, ValueError) as exc:
        raise TypeError("mat must contain real numeric values") from exc


def _require_finite_blocks(work: np.ndarray) -> None:
    """Reject non-finite matrix values using bounded temporary blocks."""
    n = work.shape[0]
    block_size = _VALIDATION_BLOCK_SIZE
    for row_start in range(0, n, block_size):
        row_stop = min(row_start + block_size, n)
        for col_start in range(0, n, block_size):
            col_stop = min(col_start + block_size, n)
            block = work[row_start:row_stop, col_start:col_stop]
            if not np.all(np.isfinite(block)):
                raise ValueError("mat must contain only finite values")


def _require_symmetric_blocks(work: np.ndarray, tolerance: float) -> None:
    """Reject asymmetry above tolerance using one triangular block set."""
    n = work.shape[0]
    block_size = _VALIDATION_BLOCK_SIZE
    # Scan only one triangular set of blocks.  allclose and the failure-only
    # difference allocation are therefore bounded by block_size squared.
    for row_start in range(0, n, block_size):
        row_stop = min(row_start + block_size, n)
        for col_start in range(row_start, n, block_size):
            col_stop = min(col_start + block_size, n)
            upper = work[row_start:row_stop, col_start:col_stop]
            lower_t = work[col_start:col_stop, row_start:row_stop].T
            if not np.allclose(upper, lower_t, rtol=0.0, atol=tolerance):
                max_asymmetry = float(np.max(np.abs(upper - lower_t)))
                raise ValueError(
                    "mat must be symmetric within symmetry_tol; "
                    f"maximum asymmetry is {max_asymmetry:.3e}"
                )


def _symmetrize_blocks_in_place(work: np.ndarray) -> None:
    """Average accepted asymmetry in place using bounded temporary blocks."""
    n = work.shape[0]
    block_size = _VALIDATION_BLOCK_SIZE
    # Cholesky consumes only one triangle.  Average accepted asymmetry in
    # bounded blocks so diagnostics refer to the matrix actually solved.
    for row_start in range(0, n, block_size):
        row_stop = min(row_start + block_size, n)
        for col_start in range(row_start, n, block_size):
            col_stop = min(col_start + block_size, n)
            upper = work[row_start:row_stop, col_start:col_stop]
            lower_t = work[col_start:col_stop, row_start:row_stop].T
            average = upper * 0.5 + lower_t * 0.5
            upper[...] = average
            if row_start != col_start:
                lower_t[...] = average


def _apply_diagonal_regularization(work: np.ndarray, regularization: float) -> None:
    """Add a validated ridge in place, rejecting dtype overflow."""
    if regularization > 0:
        try:
            with np.errstate(over="raise", invalid="raise"):
                work.flat[:: work.shape[0] + 1] += regularization
        except FloatingPointError as exc:
            raise ValueError(
                "lambda_reg is too large for the matrix floating-point dtype"
            ) from exc
        if not np.all(np.isfinite(np.diag(work))):
            raise ValueError(
                "lambda_reg is too large for the matrix floating-point dtype"
            )


def _validated_symmetric_matrix(
    mat: np.ndarray,
    lambda_reg: float,
    symmetry_tol: float,
) -> tuple[np.ndarray, float]:
    """Validate the real relationship-matrix contract and return a work copy."""
    array = _validated_matrix_array(mat)
    regularization = _validated_regularization(lambda_reg)
    tolerance = _validated_symmetry_tolerance(symmetry_tol)
    work = _matrix_work_copy(array)
    _require_finite_blocks(work)
    _require_symmetric_blocks(work, tolerance)
    _symmetrize_blocks_in_place(work)
    _apply_diagonal_regularization(work, regularization)
    return work, regularization


def _factor_or_pinv(
    target: np.ndarray,
    fallback: FallbackStrategy,
    *,
    report_rank: bool = False,
    overwrite_target: bool = False,
) -> tuple[np.ndarray, Literal["cholesky", "pinv"], int | None]:
    """Compute an inverse, optionally retaining rank from the same factorization."""
    if overwrite_target and fallback != "raise":
        raise ValueError(
            "overwrite_target requires fallback='raise'; a failed in-place "
            "factorization cannot be reused for pinv"
        )
    rank: int | None = target.shape[0] if report_rank else None
    try:
        factor, lower = scipy.linalg.cho_factor(
            target,
            lower=True,
            overwrite_a=overwrite_target,
            check_finite=False,
        )
        # LAPACK consumes column-major right-hand sides most efficiently.  The
        # identity is disposable, so let ``cho_solve`` overwrite it and reuse
        # that n-by-n allocation as the returned inverse instead of retaining
        # a second dense work array.
        identity = np.eye(target.shape[0], dtype=np.float64, order="F")
        inverse = scipy.linalg.cho_solve(
            (factor, lower),
            identity,
            overwrite_b=True,
            check_finite=False,
        )
        method: Literal["cholesky", "pinv"] = "cholesky"
    except np.linalg.LinAlgError as exc:
        if fallback == "raise":
            raise np.linalg.LinAlgError(
                "Cholesky factorization failed; the regularized matrix is not SPD. "
                "Use fallback='pinv' only when a pseudo-inverse is intended."
            ) from exc
        inverse, rank = _pseudo_inverse(target, report_rank=report_rank)
        method = "pinv"
    return inverse, method, rank


def _pseudo_inverse(
    target: np.ndarray,
    *,
    report_rank: bool,
) -> tuple[np.ndarray, int | None]:
    """Compute one promoted pseudo-inverse and optionally reuse its SVD rank."""

    if report_rank:
        # SciPy exposes the numerical rank from the same decomposition used for
        # pinv, avoiding a second O(n^3) matrix_rank SVD.
        inverse, rank = scipy.linalg.pinv(
            target.astype(np.float64, copy=False),
            return_rank=True,
            check_finite=False,
        )
        return inverse, rank
    return np.linalg.pinv(target.astype(np.float64, copy=False)), None


def _matrix_is_finite_blockwise(matrix: np.ndarray) -> bool:
    """Check a dense result with bounded temporary boolean blocks."""

    block_size = _VALIDATION_BLOCK_SIZE
    for row_start in range(0, matrix.shape[0], block_size):
        row_stop = min(row_start + block_size, matrix.shape[0])
        for col_start in range(0, matrix.shape[1], block_size):
            col_stop = min(col_start + block_size, matrix.shape[1])
            if not np.all(np.isfinite(matrix[row_start:row_stop, col_start:col_stop])):
                return False
    return True


def _inverse_residuals(
    target: np.ndarray,
    inverse: np.ndarray,
) -> tuple[float, float]:
    """Return identity residual diagnostics without a full residual matrix."""
    if not _matrix_is_finite_blockwise(inverse):
        raise FloatingPointError("inverse contains non-finite values")

    size = target.shape[0]
    block_size = _VALIDATION_BLOCK_SIZE
    squared_frobenius = 0.0
    residual_max = 0.0
    for row_start in range(0, size, block_size):
        row_stop = min(row_start + block_size, size)
        for col_start in range(0, size, block_size):
            col_stop = min(col_start + block_size, size)
            with np.errstate(over="ignore", invalid="ignore"):
                residual_block = (
                    target[row_start:row_stop, :] @ inverse[:, col_start:col_stop]
                )
            diagonal_start = max(row_start, col_start)
            diagonal_stop = min(row_stop, col_stop)
            if diagonal_start < diagonal_stop:
                diagonal = np.arange(diagonal_start, diagonal_stop)
                residual_block[
                    diagonal - row_start,
                    diagonal - col_start,
                ] -= 1.0
            if not np.all(np.isfinite(residual_block)):
                raise FloatingPointError(
                    "inverse residual computation produced non-finite values"
                )
            squared_frobenius += float(
                np.sum(residual_block * residual_block, dtype=np.float64)
            )
            residual_max = max(
                residual_max,
                float(np.max(np.abs(residual_block), initial=0.0)),
            )
    if not np.isfinite(squared_frobenius):
        raise FloatingPointError(
            "inverse residual computation produced non-finite values"
        )
    return float(np.sqrt(squared_frobenius)), residual_max


def _inverse_residuals_from_input(
    source: np.ndarray,
    inverse: np.ndarray,
    regularization: float,
    target_dtype: np.dtype,
) -> tuple[float, float]:
    """Measure the solved target after its work buffer became a factor.

    The strict Cholesky path overwrites its owned work matrix to reduce peak
    memory.  Reconstructing one bounded row stripe from the untouched caller
    input preserves diagnostics for the tolerance-symmetrized, regularized
    target without retaining another dense n-by-n array.
    """

    if not _matrix_is_finite_blockwise(inverse):
        raise FloatingPointError("inverse contains non-finite values")

    size = source.shape[0]
    squared_frobenius = 0.0
    residual_max = 0.0
    for row_start in range(0, size, _VALIDATION_BLOCK_SIZE):
        row_stop = min(row_start + _VALIDATION_BLOCK_SIZE, size)
        source_rows = np.asarray(
            source[row_start:row_stop, :],
            dtype=target_dtype,
        )
        source_columns = np.asarray(
            source[:, row_start:row_stop].T,
            dtype=target_dtype,
        )
        target_rows = source_rows * 0.5 + source_columns * 0.5
        del source_rows, source_columns
        if regularization > 0:
            local_diagonal = np.arange(row_stop - row_start)
            global_diagonal = np.arange(row_start, row_stop)
            target_rows[local_diagonal, global_diagonal] += regularization

        for col_start in range(0, size, _VALIDATION_BLOCK_SIZE):
            col_stop = min(col_start + _VALIDATION_BLOCK_SIZE, size)
            with np.errstate(over="ignore", invalid="ignore"):
                residual_block = target_rows @ inverse[:, col_start:col_stop]
            diagonal_start = max(row_start, col_start)
            diagonal_stop = min(row_stop, col_stop)
            if diagonal_start < diagonal_stop:
                diagonal = np.arange(diagonal_start, diagonal_stop)
                residual_block[
                    diagonal - row_start,
                    diagonal - col_start,
                ] -= 1.0
            if not np.all(np.isfinite(residual_block)):
                raise FloatingPointError(
                    "inverse residual computation produced non-finite values"
                )
            squared_frobenius += float(
                np.sum(residual_block * residual_block, dtype=np.float64)
            )
            residual_max = max(
                residual_max,
                float(np.max(np.abs(residual_block), initial=0.0)),
            )
        del target_rows
    if not np.isfinite(squared_frobenius):
        raise FloatingPointError(
            "inverse residual computation produced non-finite values"
        )
    return float(np.sqrt(squared_frobenius)), residual_max


ResidualCheck = Literal["auto", "full", "sampled"]
_RESIDUAL_SAMPLE_COLUMNS = 256
_SAMPLED_RESIDUAL_DIMENSION = 4096


def _validated_residual_check(residual_check: str, size: int) -> bool:
    """Validate a residual-check mode and decide whether sampling applies."""

    if residual_check not in ("auto", "full", "sampled"):
        raise ValueError("residual_check must be 'auto', 'full', or 'sampled'")
    if residual_check == "full":
        return False
    if residual_check == "sampled":
        return size > _RESIDUAL_SAMPLE_COLUMNS
    # auto: the exact identity-residual sweep costs another dense n-by-n pass
    # per inverse; switch to the deterministic column sample once the exact
    # check rivals the factorization itself in cost.
    return size > _SAMPLED_RESIDUAL_DIMENSION


def _deterministic_column_sample(size: int) -> np.ndarray:
    """Return the fixed-seed column sample used by sampled residual checks."""

    sample_size = min(_RESIDUAL_SAMPLE_COLUMNS, size)
    rng = np.random.default_rng(0)
    return np.sort(rng.choice(size, size=sample_size, replace=False))


def _accumulate_sampled_block(
    block: np.ndarray,
    sample: np.ndarray,
    row_start: int,
    row_stop: int,
    squared_frobenius: float,
    maximum: float,
) -> tuple[float, float]:
    """Fold one row stripe of a sampled residual into running diagnostics."""

    local = (sample >= row_start) & (sample < row_stop)
    block[sample[local] - row_start, np.flatnonzero(local)] -= 1.0
    if not np.all(np.isfinite(block)):
        raise FloatingPointError(
            "inverse residual computation produced non-finite values"
        )
    squared_frobenius += float(np.sum(np.square(block), dtype=np.float64))
    maximum = max(maximum, float(np.max(np.abs(block), initial=0.0)))
    return squared_frobenius, maximum


def _sampled_inverse_residuals(
    target: np.ndarray,
    inverse: np.ndarray,
    sample: np.ndarray,
) -> tuple[float, float]:
    """Estimate identity residuals from a deterministic column sample.

    ``residual_frobenius`` is the unbiased ``n / k`` scaled estimate of the
    full Frobenius norm; ``residual_max`` is the maximum over sampled columns
    only and therefore a lower bound of the true maximum.
    """

    size = target.shape[0]
    inverse_columns = inverse[:, sample]
    squared_frobenius = 0.0
    maximum = 0.0
    for row_start in range(0, size, _VALIDATION_BLOCK_SIZE):
        row_stop = min(row_start + _VALIDATION_BLOCK_SIZE, size)
        with np.errstate(over="ignore", invalid="ignore"):
            block = target[row_start:row_stop, :] @ inverse_columns
        squared_frobenius, maximum = _accumulate_sampled_block(
            block, sample, row_start, row_stop, squared_frobenius, maximum
        )
    estimate_scale = size / len(sample)
    return float(np.sqrt(squared_frobenius * estimate_scale)), maximum


def _sampled_inverse_residuals_from_input(
    source: np.ndarray,
    inverse: np.ndarray,
    regularization: float,
    target_dtype: np.dtype,
    sample: np.ndarray,
) -> tuple[float, float]:
    """Sampled variant of :func:`_inverse_residuals_from_input`."""

    size = source.shape[0]
    inverse_columns = inverse[:, sample]
    squared_frobenius = 0.0
    maximum = 0.0
    for row_start in range(0, size, _VALIDATION_BLOCK_SIZE):
        row_stop = min(row_start + _VALIDATION_BLOCK_SIZE, size)
        source_rows = np.asarray(source[row_start:row_stop, :], dtype=target_dtype)
        source_columns = np.asarray(
            source[:, row_start:row_stop].T,
            dtype=target_dtype,
        )
        target_rows = source_rows * 0.5 + source_columns * 0.5
        del source_rows, source_columns
        if regularization > 0:
            local_diagonal = np.arange(row_stop - row_start)
            global_diagonal = np.arange(row_start, row_stop)
            target_rows[local_diagonal, global_diagonal] += regularization
        with np.errstate(over="ignore", invalid="ignore"):
            block = target_rows @ inverse_columns
        del target_rows
        squared_frobenius, maximum = _accumulate_sampled_block(
            block, sample, row_start, row_stop, squared_frobenius, maximum
        )
    estimate_scale = size / len(sample)
    return float(np.sqrt(squared_frobenius * estimate_scale)), maximum


def invert_spd(
    mat: np.ndarray,
    lambda_reg: float = 0.0,
    *,
    fallback: FallbackStrategy = "raise",
    symmetry_tol: float = 1e-10,
    residual_check: ResidualCheck = "auto",
) -> InverseResult:
    """Invert a real symmetric positive-definite matrix with explicit policy.

    The default contract is strict: Cholesky failure raises
    :class:`numpy.linalg.LinAlgError`.  Set ``fallback="pinv"`` explicitly when
    a Moore-Penrose pseudo-inverse is an acceptable result.  Diagnostics always
    refer to the regularized matrix actually inverted.

    Parameters
    ----------
    mat : (n, n) array-like
        Real, finite, symmetric matrix.
    lambda_reg : float, default 0
        Non-negative diagonal regularization applied before factorization.
    fallback : {"raise", "pinv"}, default "raise"
        Action when Cholesky factorization fails.
    symmetry_tol : float, default 1e-10
        Maximum absolute asymmetry accepted before the input is rejected.
    residual_check : {"auto", "full", "sampled"}, default "auto"
        Identity-residual diagnostic mode.  ``"full"`` always measures the
        exact dense residual (an additional n-cubic sweep).  ``"sampled"``
        estimates it from 256 fixed-seed columns: the Frobenius value is an
        unbiased scaled estimate and the reported maximum is a lower bound.
        ``"auto"`` uses the exact sweep up to dimension 4096 and the sample
        beyond it.
    """
    if fallback not in ("raise", "pinv"):
        raise ValueError("fallback must be either 'raise' or 'pinv'")

    source = np.asarray(mat)
    target, regularization = _validated_symmetric_matrix(
        mat,
        lambda_reg=lambda_reg,
        symmetry_tol=symmetry_tol,
    )
    target_dtype = target.dtype
    try:
        # Optimistically reuse the work buffer even when pinv fallback is
        # permitted.  SPD inputs are the common case and should not retain a
        # separate factor solely because a fallback policy was requested.
        inverse, method, rank = _factor_or_pinv(
            target,
            "raise",
            report_rank=True,
            overwrite_target=True,
        )
    except np.linalg.LinAlgError:
        if fallback == "raise":
            raise
        # A failed in-place POTRF may have partially overwritten ``target``.
        # Rebuild the exact validated target from the untouched caller input
        # before applying the explicitly requested Moore-Penrose fallback.
        del target
        target, regularization = _validated_symmetric_matrix(
            source,
            lambda_reg=lambda_reg,
            symmetry_tol=symmetry_tol,
        )
        inverse, rank = _pseudo_inverse(target, report_rank=True)
        method = "pinv"
    assert rank is not None
    use_sampled = _validated_residual_check(residual_check, source.shape[0])
    if use_sampled:
        sample = _deterministic_column_sample(source.shape[0])
    if method == "cholesky":
        if use_sampled:
            residual_frobenius, residual_max = _sampled_inverse_residuals_from_input(
                source,
                inverse,
                regularization,
                target_dtype,
                sample,
            )
        else:
            residual_frobenius, residual_max = _inverse_residuals_from_input(
                source,
                inverse,
                regularization,
                target_dtype,
            )
    else:
        if use_sampled:
            residual_frobenius, residual_max = _sampled_inverse_residuals(
                target,
                inverse,
                sample,
            )
        else:
            residual_frobenius, residual_max = _inverse_residuals(target, inverse)
    return InverseResult(
        inverse=inverse,
        method=method,
        lambda_reg=regularization,
        fallback=fallback,
        fallback_used=method == "pinv",
        rank=rank,
        residual_frobenius=residual_frobenius,
        residual_max=residual_max,
    )


def safe_inv_spd(mat: np.ndarray, lambda_reg: float = 1e-4) -> np.ndarray:
    """
    SPD 矩阵 Cholesky 求逆（带可选正则化）。

    Parameters
    ----------
    mat : (n, n) float64
        SPD 矩阵
    lambda_reg : float
        正则化强度。mat + lambda_reg * I 后再求逆。
        默认 1e-4（经验最优，将 G 条件数从 6.3e15 降至 1e3）

    Returns
    -------
    inv_mat : (n, n) float64
        (mat + λI)⁻¹

    Notes
    -----
    This compatibility wrapper retains the historical ``ndarray`` return,
    ``lambda_reg=1e-4`` default, and pseudo-inverse fallback.  New code should
    call :func:`invert_spd` so the chosen method and diagnostics are visible.
    Invalid, non-finite, or non-symmetric inputs are rejected before solving.
    """
    source = np.asarray(mat)
    target, _ = _validated_symmetric_matrix(
        mat,
        lambda_reg=lambda_reg,
        symmetry_tol=1e-10,
    )
    try:
        inverse, _, _ = _factor_or_pinv(
            target,
            fallback="raise",
            overwrite_target=True,
        )
    except np.linalg.LinAlgError:
        del target
        target, _ = _validated_symmetric_matrix(
            source,
            lambda_reg=lambda_reg,
            symmetry_tol=1e-10,
        )
        inverse, _ = _pseudo_inverse(target, report_rank=False)
    if not _matrix_is_finite_blockwise(inverse):
        raise FloatingPointError("inverse contains non-finite values")
    return inverse


# ============================================================
# 共轭梯度法（无预条件）
# 来源: d_inverse_large.py → _cg_solve
# 验证: stage3_hp_self_validation.py Step 4
# ============================================================


def cg_solve(matvec, b, tol=1e-7, max_iter=1000):
    """
    CG 迭代求解 K·x = b（无预条件）。

    Parameters
    ----------
    matvec : callable
        矩阵-向量乘法 K @ v，签名为 matvec(v) -> ndarray
    b : (n,) ndarray
        右端项
    tol : float
        相对残差收敛阈值 ||r||/||b||
    max_iter : int
        最大迭代次数

    Returns
    -------
    x : (n,) ndarray  近似解
    it_used : int      实际迭代次数
    final_relres : float  最终相对残差
    """
    b_array = np.asarray(b, dtype=np.float64)
    x = np.zeros_like(b_array)
    r = b_array - np.asarray(matvec(x), dtype=np.float64)
    p = r.copy()
    rs_old = float(np.dot(r, r))
    b_norm = max(float(np.linalg.norm(b_array)), 1e-15)
    it_used = 0
    initial_relres = float(np.linalg.norm(r)) / b_norm
    if initial_relres <= float(tol):
        return x, it_used, initial_relres

    for i in range(int(max_iter)):
        Ap = np.asarray(matvec(p), dtype=np.float64)
        denom = float(np.dot(p, Ap))
        if abs(denom) < 1e-30:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.dot(r, r))
        rel_res = float(np.sqrt(rs_new)) / b_norm
        it_used = i + 1
        if rel_res <= float(tol):
            break
        beta = rs_new / max(rs_old, 1e-30)
        p = r + beta * p
        rs_old = rs_new
    true_residual = b_array - np.asarray(matvec(x), dtype=np.float64)
    final_relres = float(np.linalg.norm(true_residual)) / b_norm
    return x, it_used, final_relres


# ============================================================
# 预条件共轭梯度法
# 来源: d_inverse_large.py → _pcg_solve
# 验证: stage3_hp_self_validation.py Step 4
# 结果: vs Cholesky 参考解，G/D/E/D_A 的 FroDiff ≈ 1e-8
# ============================================================


def pcg_solve(matvec, b, precond, tol=1e-7, max_iter=1000):
    """
    PCG 迭代求解 K·x = b（带预条件）。

    Parameters
    ----------
    matvec : callable
        矩阵-向量乘法 K @ v，签名为 matvec(v) -> ndarray
    b : (n,) ndarray
        右端项
    precond : callable
        预条件子 M⁻¹(r)，签名为 precond(r) -> ndarray
        常用: Jacobi 预条件 → jacobi_precond(diag)
    tol : float
        相对残差收敛阈值
    max_iter : int
        最大迭代次数

    Returns
    -------
    x : (n,) ndarray  近似解
    it_used : int      实际迭代次数
    final_relres : float  最终相对残差
    """
    b_array = np.asarray(b, dtype=np.float64)
    x = np.zeros_like(b_array)
    r = b_array - np.asarray(matvec(x), dtype=np.float64)
    b_norm = max(float(np.linalg.norm(b_array)), 1e-15)
    it_used = 0
    initial_relres = float(np.linalg.norm(r)) / b_norm
    if initial_relres <= float(tol):
        return x, it_used, initial_relres

    z = np.asarray(precond(r), dtype=np.float64)
    p = z.copy()
    rz_old = float(np.dot(r, z))

    for i in range(int(max_iter)):
        Ap = np.asarray(matvec(p), dtype=np.float64)
        denom = float(np.dot(p, Ap))
        if abs(denom) < 1e-30:
            break
        alpha = rz_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rel_res = float(np.sqrt(np.dot(r, r))) / b_norm
        it_used = i + 1
        if rel_res <= float(tol):
            break
        z = np.asarray(precond(r), dtype=np.float64)
        rz_new = float(np.dot(r, z))
        beta = rz_new / max(rz_old, 1e-30)
        p = z + beta * p
        rz_old = rz_new
    true_residual = b_array - np.asarray(matvec(x), dtype=np.float64)
    final_relres = float(np.linalg.norm(true_residual)) / b_norm
    return x, it_used, final_relres


# ============================================================
# 预条件子工厂
# ============================================================


def jacobi_precond_from_diag(diag: np.ndarray):
    """
    从对角元构建 Jacobi（对角）预条件子。

    Parameters
    ----------
    diag : (n,) ndarray
        矩阵对角线元素

    Returns
    -------
    precond : callable
        签名为 precond(r) -> ndarray，返回 1/diag * r
    """
    inv_diag = 1.0 / np.maximum(np.abs(np.asarray(diag, dtype=np.float64)), 1e-15)
    return lambda r: inv_diag * np.asarray(r, dtype=np.float64)


# ============================================================
# 统一指标
# ============================================================


def residual_metrics(K: np.ndarray, K_inv: np.ndarray) -> dict:
    """
    计算 K×K⁻¹≈I 的统一指标。

    Returns
    -------
    dict 包含: n, frobenius, max_error, mean_error
    """
    n = K.shape[0]
    R = K @ K_inv - np.eye(n, dtype=np.float64)
    return {
        "n": n,
        "frobenius": float(np.linalg.norm(R, "fro")),
        "max_error": float(np.abs(R).max()),
        "mean_error": float(np.abs(R).mean()),
    }


def relative_residual(K: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    """计算 ||Kx - b|| / ||b||"""
    numer = np.linalg.norm(K @ x - b)
    denom = np.linalg.norm(b)
    return float(numer / denom) if denom > 0 else float(numer)


def solution_error(x_hat: np.ndarray, x_ref: np.ndarray) -> float:
    """计算 ||x_hat - x_ref|| / ||x_ref||"""
    return float(np.linalg.norm(x_hat - x_ref) / max(np.linalg.norm(x_ref), 1e-15))


# ============================================================
# 快速自检
# ============================================================


def run_self_check():
    """用小矩阵快速验证三个求逆方法的基本正确性。"""
    print(f"{PRODUCT_NAME} 数值内核自检...")
    np.random.seed(42)
    n = 100

    # 构造一个正定矩阵
    A = np.random.randn(n, n).astype(np.float64)
    K = A.T @ A + np.eye(n) * 1e-3

    # 1. Cholesky
    K_inv = safe_inv_spd(K, lambda_reg=0.0)
    rm = residual_metrics(K, K_inv)
    print(f"  Cholesky:        Fro={rm['frobenius']:.2e}, max={rm['max_error']:.2e}")
    assert rm["frobenius"] < 1e-8, "Cholesky 自检失败"

    # 2. PCG
    b = np.random.randn(n).astype(np.float64)
    diag = np.diag(K)
    precond = jacobi_precond_from_diag(diag)

    x_pcg, iters, relres = pcg_solve(
        lambda v: K @ v, b, precond, tol=1e-10, max_iter=500
    )
    x_ref = np.linalg.solve(K, b)
    err = solution_error(x_pcg, x_ref)
    print(f"  PCG:   iters={iters}, relres={relres:.2e}, vs_ref={err:.2e}")
    assert err < 1e-6, "PCG 自检失败"

    # 3. CG (无预条件)
    x_cg, iters, relres = cg_solve(lambda v: K @ v, b, tol=1e-10, max_iter=500)
    err = solution_error(x_cg, x_ref)
    print(f"  CG:    iters={iters}, relres={relres:.2e}, vs_ref={err:.2e}")
    assert err < 1e-6, "CG 自检失败"

    print("  [OK] 全部通过")
