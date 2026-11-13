"""Optional native-kernel loader with a documented fallback contract.

The C99+OpenMP extension ``qgmatrix._native_core`` is built on demand by
``scripts/build_native.sh`` on the target machine (x86-64 or aarch64); the
distributed wheel stays pure Python.  Every accessor returns ``None`` when
the extension is absent so callers transparently use the NumPy reference
implementation, which remains the correctness baseline and the portable
default.
"""

from __future__ import annotations

import os

import numpy as np

try:  # pragma: no cover - presence depends on a local build
    from qgmatrix import _native_core
except ImportError:  # pragma: no cover
    _native_core = None  # type: ignore[assignment]

NATIVE_AVAILABLE = _native_core is not None


def native_status() -> dict[str, object]:
    """Report native-kernel availability for logs and benchmark metadata."""

    if _native_core is None:
        return {"native_available": False, "kernels": []}
    return {
        "native_available": True,
        "kernels": [
            "tabular_a",
            "henderson_inverse",
            "tdt_operator",
            "fullsib_expand",
            "compressed_residuals",
        ],
    }


def _as_int32(values: np.ndarray, name: str) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.int32)
    if array.ndim != 1:
        raise ValueError(f"{name} 必须是一维整数数组")
    return array


def _as_float64(values: np.ndarray, name: str) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} 必须是一维浮点数组")
    return array


def tabular_a(sires: np.ndarray, dams: np.ndarray, *, out: np.ndarray) -> bool:
    """Fill ``out`` with the tabular matrix; return ``False`` when unavailable."""

    if _native_core is None:
        return False
    sire_array = _as_int32(sires, "sires")
    dam_array = _as_int32(dams, "dams")
    if sire_array.shape != dam_array.shape:
        raise ValueError("sires 与 dams 形状不一致")
    output = np.ascontiguousarray(out, dtype=np.float64)
    n = sire_array.shape[0]
    if output.shape != (n, n):
        raise ValueError("out 必须是 n x n 的 float64 矩阵")
    _native_core.tabular_a(sire_array, dam_array, output)
    if output is not out:
        out[...] = output
    return True


def henderson_inverse(
    sires: np.ndarray,
    dams: np.ndarray,
    variances: np.ndarray,
    *,
    out: np.ndarray,
) -> bool:
    """Fill ``out`` with Henderson's dense inverse; ``False`` when unavailable."""

    if _native_core is None:
        return False
    sire_array = _as_int32(sires, "sires")
    dam_array = _as_int32(dams, "dams")
    variance_array = _as_float64(variances, "variances")
    output = np.ascontiguousarray(out, dtype=np.float64)
    n = sire_array.shape[0]
    if output.shape != (n, n) or variance_array.shape != (n,):
        raise ValueError("henderson_inverse 输入形状不一致")
    _native_core.henderson_inverse(sire_array, dam_array, variance_array, output)
    if output is not out:
        out[...] = output
    return True


def tdt_operator(
    values: np.ndarray,
    sires: np.ndarray,
    dams: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray | None:
    """Return ``T D T' @ values`` computed in place on a private copy."""

    if _native_core is None:
        return None
    sire_array = _as_int32(sires, "sires")
    dam_array = _as_int32(dams, "dams")
    variance_array = _as_float64(variances, "variances")
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    n = sire_array.shape[0]
    if array.shape[0] != n:
        raise ValueError("values 行数与系谱个体数不一致")
    if array.ndim == 1:
        array = array[:, np.newaxis]
        _native_core.tdt_operator(array, sire_array, dam_array, variance_array)
        return array[:, 0]
    _native_core.tdt_operator(array, sire_array, dam_array, variance_array)
    return array


def fullsib_expand(
    class_mean_inverse: np.ndarray,
    member_indices: tuple[tuple[int, ...], ...],
    class_sizes: np.ndarray,
    contrast_eigenvalues: np.ndarray,
    *,
    out: np.ndarray,
) -> bool:
    """Expand the compressed inverse into ``out``; ``False`` when unavailable."""

    if _native_core is None:
        return False
    inverse = np.ascontiguousarray(out, dtype=np.float64)
    individual_count = inverse.shape[0]
    class_count = len(member_indices)
    cmi = np.ascontiguousarray(class_mean_inverse, dtype=np.float64)
    if cmi.shape != (class_count, class_count):
        raise ValueError("class_mean_inverse 形状与类数不一致")
    members_flat = np.concatenate(
        [np.asarray(indices, dtype=np.int32) for indices in member_indices]
    )
    offsets = np.empty(class_count + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum([len(indices) for indices in member_indices], out=offsets[1:])
    if int(offsets[-1]) != individual_count:
        # Isolated individuals are written by the caller; the kernel only
        # covers class members.
        if int(offsets[-1]) > individual_count:
            raise ValueError("类成员总数超过矩阵阶数")
    sizes = _as_float64(class_sizes, "class_sizes")
    contrast = _as_float64(contrast_eigenvalues, "contrast_eigenvalues")
    _native_core.fullsib_expand(
        inverse,
        cmi,
        members_flat,
        offsets,
        sizes,
        contrast,
        int(individual_count),
        int(class_count),
    )
    if inverse is not out:
        out[...] = inverse
    return True


def compressed_residuals(
    class_mean: np.ndarray,
    class_mean_inverse: np.ndarray,
    class_sizes: np.ndarray,
    contrast_eigenvalues: np.ndarray,
    regularization: float,
    isolated_count: int,
) -> tuple[float, float] | None:
    """Return ``(frobenius, max)`` diagnostics; ``None`` when unavailable."""

    if _native_core is None:
        return None
    class_count = class_mean.shape[0]
    cm = np.ascontiguousarray(class_mean, dtype=np.float64)
    cmi = np.ascontiguousarray(class_mean_inverse, dtype=np.float64)
    sizes = _as_float64(class_sizes, "class_sizes")
    roots = np.ascontiguousarray(np.sqrt(sizes), dtype=np.float64)
    contrast = _as_float64(contrast_eigenvalues, "contrast_eigenvalues")
    frobenius, residual_max = _native_core.compressed_residuals(
        cm,
        cmi,
        sizes,
        roots,
        contrast,
        float(regularization),
        int(class_count),
        int(isolated_count),
    )
    return float(frobenius), float(residual_max)


__all__ = [
    "NATIVE_AVAILABLE",
    "NATIVE_BUILD_HINT",
    "compressed_residuals",
    "fullsib_expand",
    "henderson_inverse",
    "native_status",
    "tabular_a",
    "tdt_operator",
]


NATIVE_BUILD_HINT = (
    "原生内核未加载；如需加速请运行 scripts/build_native.sh "
    f"(当前 qgmatrix 包目录: {os.path.dirname(__file__)})"
)
