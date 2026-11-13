"""Single-step additive and dominance matrix construction."""

from __future__ import annotations

import gc
from typing import Any, Sequence

import numpy as np
import scipy.linalg

from ._logging import log
from .linalg import _symmetrize_blocks_in_place
from .validation import normalize_ids, validate_relationship_matrix


def _align_matrix_ids(
    ids_a: Sequence[Any], ids_g: Sequence[Any]
) -> tuple[list[str], list[int], list[int], list[int]]:
    """Return common IDs and their A/G indices using canonical string IDs."""

    normalized_a = normalize_ids(ids_a, matrix_name="A")
    normalized_g = normalize_ids(ids_g, matrix_name="G")
    pedigree_id_set = set(normalized_a)
    genomic_only_ids = [value for value in normalized_g if value not in pedigree_id_set]
    if genomic_only_ids:
        preview = ", ".join(repr(value) for value in genomic_only_ids[:5])
        if len(genomic_only_ids) > 5:
            preview += ", ..."
        raise ValueError(f"G 中的个体必须全部存在于 A 中；未找到: {preview}")

    genomic_id_set = set(normalized_g)
    common_ids = [value for value in normalized_a if value in genomic_id_set]
    if not common_ids:
        raise ValueError("错误: A 矩阵和 G 矩阵之间没有共同的个体 ID！")

    id_map_a = {
        individual_id: index for index, individual_id in enumerate(normalized_a)
    }
    id_map_g = {
        individual_id: index for index, individual_id in enumerate(normalized_g)
    }
    genomic_indices_in_a = [id_map_a[value] for value in common_ids]
    genomic_indices_in_g = [id_map_g[value] for value in common_ids]
    genomic_indices_in_a_set = set(genomic_indices_in_a)
    pedigree_only_indices = [
        index for index in range(len(ids_a)) if index not in genomic_indices_in_a_set
    ]
    return (
        common_ids,
        genomic_indices_in_a,
        genomic_indices_in_g,
        pedigree_only_indices,
    )


def _regularize_block(block: np.ndarray, lambda_reg: float) -> np.ndarray:
    """Apply the legacy diagonal ridge to one target block."""

    if lambda_reg > 0:
        regularized = np.array(block, dtype=np.float64, copy=True)
        try:
            with np.errstate(over="raise", invalid="raise"):
                regularized.flat[:: regularized.shape[0] + 1] += lambda_reg
        except FloatingPointError as exc:
            raise ValueError("lambda_reg 对当前 H/H_D 数值尺度过大") from exc
        return regularized
    return block


def _regularize_blocks(
    a22: np.ndarray, g22: np.ndarray, lambda_reg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the legacy diagonal regularization to the two target blocks."""

    return _regularize_block(a22, lambda_reg), _regularize_block(g22, lambda_reg)


def _symmetric_cross_block(
    matrix: np.ndarray,
    row_indices: list[int],
    column_indices: list[int],
) -> np.ndarray:
    """Extract one block from the same averaged target used by ``invert_spd``."""

    block = matrix[np.ix_(row_indices, column_indices)]
    block *= 0.5
    block_size = 512
    for row_start in range(0, len(row_indices), block_size):
        row_stop = min(row_start + block_size, len(row_indices))
        for column_start in range(0, len(column_indices), block_size):
            column_stop = min(column_start + block_size, len(column_indices))
            block[row_start:row_stop, column_start:column_stop] += (
                matrix[
                    np.ix_(
                        column_indices[column_start:column_stop],
                        row_indices[row_start:row_stop],
                    )
                ].T
                * 0.5
            )
    return block


def _finite_real_option(value: Any, name: str, *, nonnegative: bool = False) -> float:
    """Normalize a public numerical option without accepting bool or complex."""

    if (
        isinstance(value, (bool, np.bool_))
        or not np.isscalar(value)
        or not np.isrealobj(value)
    ):
        raise TypeError(f"{name} 必须是有限实数")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} 必须是有限实数") from exc
    if not np.isfinite(normalized):
        raise ValueError(f"{name} 必须是有限实数")
    if nonnegative and normalized < 0:
        raise ValueError(f"{name} 必须是非负实数")
    return normalized


def _bool_option(value: Any, name: str) -> bool:
    """Accept only explicit booleans for precision-affecting options."""

    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} 必须是布尔值")
    return bool(value)


def _invert_spd(block: np.ndarray, singular_warning: str) -> np.ndarray:
    """Invert one target block with the historical Cholesky/pinv fallback."""

    n22 = int(block.shape[0])
    try:
        factor, lower = scipy.linalg.cho_factor(block, lower=True, check_finite=False)
        identity = np.eye(n22, dtype=np.float64, order="F")
        return scipy.linalg.cho_solve(
            (factor, lower),
            identity,
            overwrite_b=True,
            check_finite=False,
        )
    except np.linalg.LinAlgError:
        log(singular_warning)
        return np.linalg.pinv(block)


def _compute_target_delta(
    a22: np.ndarray,
    a22_inverse: np.ndarray,
    g22_inverse: np.ndarray,
    tau: float,
    omega: float,
) -> np.ndarray:
    """Compute the target H22 block and return its correction over A22."""

    mixed_inverse = tau * g22_inverse + (1.0 - omega) * a22_inverse
    log("正在计算混合逆矩阵 H22...")
    # The mixed inverse of SPD blocks is SPD: Cholesky inversion costs 4/3 m^3
    # flops versus 2 m^3 for the general LU path previously used here.
    h22 = _invert_spd(
        mixed_inverse,
        "警告: H22 混合逆矩阵奇异，使用伪逆 (pinv)...",
    )
    delta = h22 - a22
    del h22
    gc.collect()
    return delta


def _build_aligned_matrix(
    base_matrix: np.ndarray,
    genomic_matrix: np.ndarray,
    pedigree_only_indices: list[int],
    genomic_indices_in_a: list[int],
    genomic_indices_in_g: list[int],
    tau: float,
    omega: float,
    lambda_reg: float,
) -> np.ndarray:
    """Build aligned blocks while releasing each dense temporary after use."""

    a22 = base_matrix[np.ix_(genomic_indices_in_a, genomic_indices_in_a)]
    _symmetrize_blocks_in_place(a22)
    a12 = _symmetric_cross_block(
        base_matrix,
        pedigree_only_indices,
        genomic_indices_in_a,
    )

    if tau == 0.0:
        # The genomic term is multiplied by zero.  Avoid materializing G22 and
        # its O(m^3) inverse; derive H22 directly from the regularized A22 term.
        a22_regularized = _regularize_block(a22, lambda_reg)
        if omega == 1.0:
            # Preserve the historical Moore-Penrose result for a zero mixed
            # inverse.  Direct H^-1 correctly rejects this singular case.
            delta = -a22.copy()
        else:
            # Reuse the one matrix-sized correction allocation as H22.
            delta = a22_regularized.copy()
            delta /= 1.0 - omega
            delta -= a22
    else:
        g22 = genomic_matrix[np.ix_(genomic_indices_in_g, genomic_indices_in_g)]
        _symmetrize_blocks_in_place(g22)
        a22_regularized, g22_regularized = _regularize_blocks(
            a22,
            g22,
            lambda_reg,
        )
        log("正在对 G22 求逆...")
        g22_inverse = _invert_spd(
            g22_regularized,
            "警告: G22 奇异，使用伪逆 (pinv)...",
        )

    log("正在对 A22 求逆...")
    a22_inverse = _invert_spd(a22_regularized, "警告: A22 奇异，使用伪逆 (pinv)...")
    if tau != 0.0:
        delta = _compute_target_delta(a22, a22_inverse, g22_inverse, tau, omega)
        del g22, g22_regularized, g22_inverse
    del a22, a22_regularized

    log("正在计算修正项并组装 H 矩阵...")
    projection = a12 @ a22_inverse
    del a12, a22_inverse
    gc.collect()

    h12_correction = projection @ delta
    h11_correction = h12_correction @ projection.T
    del projection
    gc.collect()

    h_matrix = base_matrix.copy()
    _symmetrize_blocks_in_place(h_matrix)
    log("正在应用 H22 修正...")
    h_matrix[np.ix_(genomic_indices_in_a, genomic_indices_in_a)] += delta
    del delta
    gc.collect()

    if pedigree_only_indices:
        log("正在应用 H12/H21/H11 修正...")
        h_matrix[np.ix_(pedigree_only_indices, genomic_indices_in_a)] += h12_correction
        h_matrix[np.ix_(genomic_indices_in_a, pedigree_only_indices)] += (
            h12_correction.T
        )
        del h12_correction
        gc.collect()
        h_matrix[np.ix_(pedigree_only_indices, pedigree_only_indices)] += h11_correction
        del h11_correction
        gc.collect()

    return h_matrix


class HMatrixBuilder:
    """Construct an ``H`` matrix with the legacy Martini block formulation."""

    def __init__(
        self,
        A: np.ndarray,
        ids_A: Sequence[Any],
        G: np.ndarray,
        ids_G: Sequence[Any],
    ) -> None:
        additive, self.ids_A = validate_relationship_matrix(A, ids_A, matrix_name="A")
        genomic, self.ids_G = validate_relationship_matrix(G, ids_G, matrix_name="G")
        # Keep validated source arrays in their original dtype.  Each compute
        # call chooses a local work dtype, avoiding float32 -> float64 ->
        # float32 round trips and avoiding persistent builder-state mutation.
        self.A = additive
        self.G = genomic

    def compute(
        self,
        tau: float = 1.0,
        omega: float = 1.0,
        use_float32: bool = False,
        lambda_reg: float = 0.0,
    ) -> tuple[np.ndarray, Sequence[Any]]:
        """Build ``H`` using the Martini block formulation.

        ``lambda_reg=0`` is the canonical formulation and therefore the default.
        A positive value retains the historical dual-ridge behavior, which adds
        the same diagonal ridge to both A22 and G22 before inversion.
        """

        tau = _finite_real_option(tau, "tau")
        omega = _finite_real_option(omega, "omega")
        use_float32 = _bool_option(use_float32, "use_float32")
        lambda_reg = _finite_real_option(lambda_reg, "lambda_reg", nonnegative=True)

        log(
            "开始构建 H 矩阵 "
            f"(Martini 逻辑, tau={tau}, omega={omega}, lambda_reg={lambda_reg})..."
        )
        if use_float32:
            log("正在将 A 和 G 矩阵转换为 float32 精度以节省内存...")
            additive = self.A.astype(np.float32, copy=False)
            genomic = self.G.astype(np.float32, copy=False)
        else:
            log("保持 float64 精度进行高精度计算...")
            additive = self.A.astype(np.float64, copy=False)
            genomic = self.G.astype(np.float64, copy=False)

        (
            common_ids,
            genomic_indices_in_a,
            genomic_indices_in_g,
            pedigree_only_indices,
        ) = _align_matrix_ids(self.ids_A, self.ids_G)
        log(f"系谱总个体数: {len(self.ids_A)}")
        log(f"有基因型个体数: {len(common_ids)}")
        log(f"无基因型个体数: {len(pedigree_only_indices)}")

        h_matrix = _build_aligned_matrix(
            additive,
            genomic,
            pedigree_only_indices,
            genomic_indices_in_a,
            genomic_indices_in_g,
            tau,
            omega,
            lambda_reg,
        )
        return h_matrix, self.ids_A


def build_hd_matrix(
    D_A: np.ndarray,
    ids_DA: Sequence[Any],
    D_G: np.ndarray,
    ids_DG: Sequence[Any],
    tau: float = 1.0,
    omega: float = 1.0,
    use_float32: bool = False,
    lambda_reg: float = 0.0,
) -> tuple[np.ndarray, Sequence[Any]]:
    """Build H_D with canonical zero-ridge or explicit legacy regularization.

    Positive ``lambda_reg`` values apply the historical dual-ridge behavior to
    both D_A22 and D_G22; they are not part of the canonical formula.
    """

    builder = HMatrixBuilder(D_A, ids_DA, D_G, ids_DG)
    return builder.compute(
        tau=tau,
        omega=omega,
        use_float32=use_float32,
        lambda_reg=lambda_reg,
    )


__all__ = ["HMatrixBuilder", "build_hd_matrix"]
