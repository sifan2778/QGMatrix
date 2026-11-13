"""Equivalence tests for the optional native kernels and their fallbacks.

Every test exercises the portable NumPy reference implementation; when the
native extension has been built in place (``scripts/build_native.sh``) the
same tests additionally prove that the C kernels reproduce the reference
results.  This is what makes one source tree valid on both x86-64 and
aarch64 without architecture branches.
"""

import numpy as np
import pytest

from qgmatrix import _accel
from qgmatrix.additive_inverse import (
    _accumulate_inverse,
    _apply_additive_operator,
    _mendelian_variances,
)
from qgmatrix.linalg import _gram_accumulate_upper, _mirror_upper_triangle
from qgmatrix.pedigree import _tabular_recurrence
from qgmatrix.pedigree_inverse import (
    _compressed_residuals,
    _expand_compressed_inverse_reference,
)


def _random_ordered_pedigree(rng, n, founder_fraction=0.2):
    """Return (sires, dams) with parents strictly before offspring."""

    sires = np.full(n, -1, dtype=np.int64)
    dams = np.full(n, -1, dtype=np.int64)
    founder_count = max(2, int(n * founder_fraction))
    for index in range(founder_count, n):
        sires[index] = int(rng.integers(0, index))
        dams[index] = int(rng.integers(0, index))
    return sires, dams


@pytest.fixture
def reference_only(monkeypatch):
    """Force every accelerator call onto the NumPy reference path."""

    monkeypatch.setattr(_accel, "_native_core", None)


@pytest.fixture
def native_required():
    """Skip when the native extension was not built in place."""

    if not _accel.NATIVE_AVAILABLE:
        pytest.skip("native kernels not built; run scripts/build_native.sh")


def _with_reference_path(monkeypatch, function, *args, **kwargs):
    """Run one accelerator dispatch on the reference path and restore."""

    monkeypatch.setattr(_accel, "_native_core", None)
    result = function(*args, **kwargs)
    monkeypatch.undo()
    return result


def test_native_status_report_is_consistent():
    status = _accel.native_status()
    assert status["native_available"] is _accel.NATIVE_AVAILABLE
    if _accel.NATIVE_AVAILABLE:
        assert "tabular_a" in status["kernels"]


def test_mendelian_variances_vectorized_matches_branching(reference_only):
    rng = np.random.default_rng(11)
    n = 400
    sires, dams = _random_ordered_pedigree(rng, n, founder_fraction=0.3)
    inbreeding = rng.uniform(0.0, 0.6, size=n)

    variances = _mendelian_variances(
        inbreeding,
        sires,
        dams,
        [str(index) for index in range(n)],
    )

    expected = np.ones(n)
    for index in range(n):
        sire, dam = int(sires[index]), int(dams[index])
        if sire == -1 and dam == -1:
            expected[index] = 1.0
        elif sire == -1 or dam == -1:
            parent = dam if sire == -1 else sire
            expected[index] = 0.75 - 0.25 * inbreeding[parent]
        else:
            expected[index] = 0.5 - 0.25 * (inbreeding[sire] + inbreeding[dam])
    np.testing.assert_array_equal(variances, expected)
    assert (variances > 0).all()


def test_tabular_recurrence_matches_reference(reference_only):
    rng = np.random.default_rng(23)
    n = 300
    sires, dams = _random_ordered_pedigree(rng, n)

    matrix = np.zeros((n, n))
    _tabular_recurrence(matrix, sires, dams)

    expected = np.zeros((n, n))
    for index in range(n):
        sire, dam = int(sires[index]), int(dams[index])
        if index > 0:
            if sire != -1 and dam != -1:
                expected[index, :index] = 0.5 * (
                    expected[sire, :index] + expected[dam, :index]
                )
            elif sire != -1:
                expected[index, :index] = 0.5 * expected[sire, :index]
            elif dam != -1:
                expected[index, :index] = 0.5 * expected[dam, :index]
            expected[:index, index] = expected[index, :index]
        inbreeding = 0.5 * expected[sire, dam] if sire != -1 and dam != -1 else 0.0
        expected[index, index] = 1.0 + inbreeding
    np.testing.assert_array_equal(matrix, expected)


def test_native_tabular_matches_reference(native_required, monkeypatch):
    rng = np.random.default_rng(23)
    n = 500
    sires, dams = _random_ordered_pedigree(rng, n)

    reference = _with_reference_path(
        monkeypatch, _tabular_recurrence, np.zeros((n, n)), sires, dams
    )
    native = np.zeros((n, n))
    _tabular_recurrence(native, sires, dams)
    np.testing.assert_array_equal(native, reference)


def _variances_for(rng, sires, dams, n):
    additive = np.zeros((n, n))
    _tabular_recurrence(additive, sires, dams)
    inbreeding = np.diag(additive).copy() - 1.0
    return _mendelian_variances(
        inbreeding, sires, dams, [str(index) for index in range(n)]
    )


def test_native_henderson_matches_reference(native_required, monkeypatch):
    rng = np.random.default_rng(29)
    n = 400
    sires, dams = _random_ordered_pedigree(rng, n)
    variances = _variances_for(rng, sires, dams, n)

    # _accumulate_inverse fills its output in place and returns None, so the
    # buffer must be created before entering the reference-path helper.
    reference = np.zeros((n, n))
    _with_reference_path(
        monkeypatch,
        _accumulate_inverse,
        reference,
        sires,
        dams,
        variances,
    )
    native = np.zeros((n, n))
    assert _accel.henderson_inverse(sires, dams, variances, out=native)
    np.testing.assert_array_equal(native, reference)


def test_native_tdt_operator_matches_reference(native_required, monkeypatch):
    rng = np.random.default_rng(31)
    n = 350
    sires, dams = _random_ordered_pedigree(rng, n)
    variances = _variances_for(rng, sires, dams, n)
    values = rng.standard_normal((n, 4))

    reference = _with_reference_path(
        monkeypatch, _apply_additive_operator, values, sires, dams, variances
    )
    native = _apply_additive_operator(values, sires, dams, variances)
    np.testing.assert_array_equal(native, reference)


class _FullSibPartitionStub:
    """Minimal partition shape consumed by the reference expansion loop."""

    def __init__(self, member_indices):
        self.member_indices = tuple(tuple(indices) for indices in member_indices)
        self.full_sib_class_count = len(self.member_indices)


def _fullsib_problem(rng, class_member_counts):
    """Build a compressed-inverse expansion problem and its partition."""

    member_indices = []
    cursor = 0
    for count in class_member_counts:
        member_indices.append(tuple(range(cursor, cursor + count)))
        cursor += count
    class_count = len(member_indices)
    root = rng.standard_normal((class_count, class_count))
    class_mean = root @ root.T + np.eye(class_count)
    class_mean_inverse = np.linalg.inv(class_mean)
    class_sizes = np.asarray(class_member_counts, dtype=np.float64)
    contrasts = 1.0 + rng.uniform(0.1, 1.0, size=class_count)
    return member_indices, class_mean, class_mean_inverse, class_sizes, contrasts


def test_native_fullsib_expand_matches_reference(native_required, monkeypatch):
    rng = np.random.default_rng(37)
    member_indices, _, class_mean_inverse, class_sizes, contrasts = _fullsib_problem(
        rng, [1, 3, 2, 1, 4]
    )
    individual_count = int(class_sizes.sum())

    reference = np.zeros((individual_count, individual_count))
    _expand_compressed_inverse_reference(
        class_mean_inverse,
        _FullSibPartitionStub(member_indices),
        class_sizes,
        contrasts,
        reference,
    )
    native = np.zeros((individual_count, individual_count))
    assert _accel.fullsib_expand(
        class_mean_inverse,
        tuple(member_indices),
        class_sizes,
        contrasts,
        out=native,
    )
    np.testing.assert_array_equal(native, reference)


def test_compressed_residuals_vectorized_matches_double_loop():
    rng = np.random.default_rng(41)
    _, class_mean, class_mean_inverse, class_sizes, contrasts = _fullsib_problem(
        rng, [2, 3, 1, 2]
    )
    result = _compressed_residuals(
        class_mean, class_mean_inverse, class_sizes, contrasts, 0.01, 3
    )

    # Re-derive both diagnostics with the historical explicit double loop.
    class_count = len(class_sizes)
    mean_target = class_mean.copy()
    mean_target.flat[:: class_count + 1] += 0.01
    mean_residual = mean_target @ class_mean_inverse
    mean_residual.flat[:: class_count + 1] -= 1.0
    contrast_errors = np.zeros(class_count)
    repeated = class_sizes > 1
    contrast_errors[repeated] = contrasts[repeated] * (1.0 / contrasts[repeated]) - 1.0
    isolated_error = (1.0 + 0.01) * (1.0 / (1.0 + 0.01)) - 1.0
    squared = float(np.sum(mean_residual**2))
    squared += float(np.sum((class_sizes - 1.0) * contrast_errors**2))
    squared += float(3 * isolated_error**2)
    roots = np.sqrt(class_sizes)
    loop_max = abs(isolated_error)
    for row in range(class_count):
        size = int(class_sizes[row])
        for column in range(class_count):
            if row != column:
                loop_max = max(
                    loop_max,
                    abs(mean_residual[row, column] / (roots[row] * roots[column])),
                )
                continue
            mean_value = mean_residual[row, row] / size
            if size == 1:
                loop_max = max(loop_max, abs(mean_value))
            else:
                contrast = contrast_errors[row]
                loop_max = max(
                    loop_max,
                    abs(mean_value + contrast * (1.0 - 1.0 / size)),
                    abs(mean_value - contrast / size),
                )
    np.testing.assert_allclose(
        result, (np.sqrt(squared), loop_max), rtol=1e-12, atol=1e-14
    )


def test_gram_accumulate_matches_gemm():
    rng = np.random.default_rng(43)
    n, b = 120, 37
    blocks = [rng.standard_normal((n, b)) for _ in range(3)]

    accumulator = np.zeros((n, n), order="F")
    for block in blocks:
        _gram_accumulate_upper(accumulator, block)
    mirrored = _mirror_upper_triangle(accumulator)

    expected = sum(block @ block.T for block in blocks)
    np.testing.assert_allclose(mirrored, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(mirrored, mirrored.T)
