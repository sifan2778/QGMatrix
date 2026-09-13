#!/usr/bin/env python3
"""
HPmatrix 求逆模块（已验证版本）
================================
本模块仅包含经过 stage3 准确性验证的求逆方法。

验证链路（2026-07-09）:
  数据: 系谱 6,473 个体 + 基因型 3,534 个体
  方法: HPmatrix 构建的矩阵 × 本模块求逆 → 与 scipy Cholesky 参考解对比

已验证的方法：
  safe_inv_spd()   — Cholesky 直接求逆（精度达机器精度，作为黄金标准）
  pcg_solve()      — 预条件共轭梯度法（vs Cholesky 参考解，FroDiff ≈ 1e-8）
  cg_solve()       — 无预条件共轭梯度法

未包含在此模块中的代码（未通过验证或未验证）：
  run_inverse_block.py  — 生产管线，使用的是不同的 SciPy CG + λ=1e-6，从未验证
  woodbury_experiment.py — Woodbury/PCG matfree 求解器，验证未收敛（max_iter=200 打满）
"""

import warnings

import numpy as np
import scipy.linalg


# ============================================================
# Cholesky 直接求逆 — 黄金标准
# 来源: build_h_inverse.py → _safe_inv_spd
# 验证: stage3_hp_self_validation.py Step 1
# 结果: 全部 7 类矩阵 K×K⁻¹≈I，Fro < 1e-10
# ============================================================

def safe_inv_spd(mat: np.ndarray, lambda_reg: float = 1e-4,
                 allow_pinv: bool = False) -> np.ndarray:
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
    """
    mat = np.asarray(mat)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("mat 必须是方阵")
    if not np.isfinite(mat).all():
        raise ValueError("mat 包含 NaN 或 Inf")
    if lambda_reg < 0:
        raise ValueError("lambda_reg 必须大于或等于 0")

    n = int(mat.shape[0])
    # 求逆始终在 float64 中完成；float32 对病态关系矩阵不够稳定。
    mat = np.asarray(mat, dtype=np.float64)
    mat = 0.5 * (mat + mat.T)
    if lambda_reg > 0:
        mat = mat + np.eye(n, dtype=np.float64) * float(lambda_reg)
    try:
        c, lower = scipy.linalg.cho_factor(mat, lower=True, check_finite=False)
        inv_mat = scipy.linalg.cho_solve(
            (c, lower), np.eye(n, dtype=np.float64), check_finite=False
        )
        return 0.5 * (inv_mat + inv_mat.T)
    except scipy.linalg.LinAlgError as e:
        if not allow_pinv:
            raise ValueError(
                "矩阵不是正定矩阵；请检查输入或显式增加 lambda_reg。"
                "如确实需要 Moore-Penrose 伪逆，请设置 allow_pinv=True。"
            ) from e
        warnings.warn("Cholesky 失败，改用 Moore-Penrose 伪逆", RuntimeWarning)
        return np.linalg.pinv(mat, hermitian=True)


# ============================================================
# 共轭梯度法（无预条件）
# 来源: d_inverse_large.py → _cg_solve
# 验证: stage3_hp_self_validation.py Step 4
# ============================================================

def cg_solve(matvec, b, tol=1e-7, max_iter=1000, raise_on_nonconvergence=False):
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
    x = np.zeros_like(b, dtype=np.float64)
    r = b - np.asarray(matvec(x), dtype=np.float64)
    p = r.copy()
    rs_old = float(np.dot(r, r))
    b_norm = max(float(np.sqrt(np.dot(b, b))), 1e-15)
    it_used = 0
    final_relres = 1.0

    for i in range(int(max_iter)):
        Ap = np.asarray(matvec(p), dtype=np.float64)
        denom = float(np.dot(p, Ap))
        if denom <= 0 or not np.isfinite(denom):
            raise ValueError("CG 检测到非正定算子或数值溢出")
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(np.dot(r, r))
        rel_res = float(np.sqrt(rs_new)) / b_norm
        it_used = i + 1
        if rel_res <= float(tol):
            rs_old = rs_new
            final_relres = rel_res
            break
        beta = rs_new / max(rs_old, 1e-30)
        p = r + beta * p
        rs_old = rs_new
    else:
        final_relres = float(np.sqrt(rs_old)) / b_norm

    final_relres = float(np.linalg.norm(np.asarray(matvec(x)) - b)) / b_norm
    if final_relres > float(tol) and raise_on_nonconvergence:
        raise RuntimeError(
            f"CG 未收敛: iterations={it_used}, relres={final_relres:.3e}, tol={tol:.3e}"
        )
    return x, it_used, final_relres


# ============================================================
# 预条件共轭梯度法
# 来源: d_inverse_large.py → _pcg_solve
# 验证: stage3_hp_self_validation.py Step 4
# 结果: vs Cholesky 参考解，G/D/E/D_A 的 FroDiff ≈ 1e-8
# ============================================================

def pcg_solve(matvec, b, precond, tol=1e-7, max_iter=1000,
              raise_on_nonconvergence=False):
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
    x = np.zeros_like(b, dtype=np.float64)
    r = b - np.asarray(matvec(x), dtype=np.float64)
    z = np.asarray(precond(r), dtype=np.float64)
    p = z.copy()
    rz_old = float(np.dot(r, z))
    if rz_old <= 0 or not np.isfinite(rz_old):
        raise ValueError("预条件子必须保持正定性")
    b_norm = max(float(np.sqrt(np.dot(b, b))), 1e-15)
    it_used = 0
    final_relres = 1.0

    for i in range(int(max_iter)):
        Ap = np.asarray(matvec(p), dtype=np.float64)
        denom = float(np.dot(p, Ap))
        if denom <= 0 or not np.isfinite(denom):
            raise ValueError("PCG 检测到非正定算子或数值溢出")
        alpha = rz_old / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rel_res = float(np.sqrt(np.dot(r, r))) / b_norm
        it_used = i + 1
        if rel_res <= float(tol):
            final_relres = rel_res
            break
        z = np.asarray(precond(r), dtype=np.float64)
        rz_new = float(np.dot(r, z))
        if rz_new <= 0 or not np.isfinite(rz_new):
            raise ValueError("预条件子在迭代中失去正定性")
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
    else:
        final_relres = float(np.sqrt(np.dot(r, r))) / b_norm

    # 使用真实算子重新计算一次残差，不能只相信递推残差。
    final_relres = float(np.linalg.norm(np.asarray(matvec(x)) - b)) / b_norm
    if final_relres > float(tol) and raise_on_nonconvergence:
        raise RuntimeError(
            f"PCG 未收敛: iterations={it_used}, relres={final_relres:.3e}, tol={tol:.3e}"
        )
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

def residual_metrics(K: np.ndarray, K_inv: np.ndarray,
                     lambda_reg: float = 0.0) -> dict:
    """
    计算 K×K⁻¹≈I 的统一指标。

    Returns
    -------
    dict 包含: n, frobenius, max_error, mean_error
    """
    K = np.asarray(K, dtype=np.float64)
    K_inv = np.asarray(K_inv, dtype=np.float64)
    n = K.shape[0]
    target = K + np.eye(n, dtype=np.float64) * float(lambda_reg)
    R = target @ K_inv - np.eye(n, dtype=np.float64)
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
    print("HPmatrix_verified 自检...")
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


if __name__ == "__main__":
    run_self_check()
