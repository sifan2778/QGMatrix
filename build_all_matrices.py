
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
build_all_matrices.py
------------------------------------------------------
统一矩阵构建工具 (Unified Matrix Builder)
整合了 A、G、D、E 和 H 矩阵的构建逻辑，旨在为 HPmatrix 提供一个单一的入口点。

功能：
1. 构建 A 矩阵 (加性遗传关系矩阵) - 基于系谱 (Tabular Method)
2. 构建 G 矩阵 (基因组关系矩阵) - 基于基因型 (VanRaden Method 1)
3. 构建 D 矩阵 (显性关系矩阵) - 基于基因型 (Vitezica Method)
4. 构建 E 矩阵 (上位性关系矩阵) - 基于 G 矩阵的 Hadamard 积 (Additive x Additive)
5. 构建 H 矩阵 (单步法关系矩阵) - 基于 AGHmatrix/Martini 理论 (Inverse Scaling)

作者: 陈思凡
日期: 2026-03-12
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import scipy.linalg
from datetime import datetime

# ==============================================================================
# Configuration Section (配置区域)
# ==============================================================================
# 运行说明：
# 1. 确保 CONFIG['enabled'] = True
# 2. 修改下方的文件路径为您自己的数据路径
# 3. 直接运行脚本：python build_all_matrices.py
# 4. 结果文件将保存在 out_prefix 指定的文件夹中

CONFIG = {
    # Keep disabled in shared code. Prefer explicit CLI arguments.
    'enabled': False,
    'pedigree_file': None,
    'plink_prefix': None,
    'out_prefix': 'output/matrix',
    'tau': 1.0,
    'omega': 1.0,
    'bending': 0.01,
    'use_float32': False,
    'build_DE': True,  # legacy name: enables D_G, E, and H_D; it does not build DE
    'lambda_reg': 1e-4,
}

# 尝试导入 pysnptools，用于处理 PLINK 文件
try:
    from pysnptools.snpreader import Bed
except ImportError:
    # 仅当需要构建 G 矩阵时才必须
    pass

def log(message):
    """打印带时间戳的日志信息"""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

# ==============================================================================
# Part 1: A 矩阵构建逻辑 (Tabular Method)
# ==============================================================================

def load_pedigree(ped_file):
    """
    读取系谱文件。
    假设格式: ID Sire Dam (前三列)
    缺失值将被统一转换为 '0'。
    """
    log(f"读取系谱文件: {ped_file}")
    try:
        # 始终先按无表头读取，再显式识别常见表头。这样既支持原始三列系谱，
        # 也不会把 ``ID Sire Dam`` / ``index sir dam`` 当成一个虚假个体。
        df = pd.read_csv(ped_file, sep=r'\s+', header=None, dtype=str,
                         comment='#')
        if len(df.columns) < 3:
            df = pd.read_csv(ped_file, sep=',', header=None, dtype=str,
                             comment='#')
    except Exception as e:
        raise ValueError(f"无法读取系谱文件 {ped_file}: {e}") from e

    if len(df.columns) < 3 or df.empty:
        raise ValueError(f"系谱文件必须至少包含三列且不能为空: {ped_file}")

    header_aliases = (
        {'id', 'index', 'animal', 'animal_id', 'individual', 'individual_id'},
        {'sire', 'sir', 'father', 'father_id'},
        {'dam', 'mother', 'mother_id'},
    )
    first = [str(df.iat[0, i]).strip().lower() for i in range(3)]
    if all(first[i] in header_aliases[i] for i in range(3)):
        df = df.iloc[1:].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"系谱文件只有表头，没有数据: {ped_file}")
        
    # 取前三列并重命名
    ped = df.iloc[:, 0:3].copy()
    ped.columns = ['ID', 'Sire', 'Dam']
    
    # 清理缺失值
    ped.fillna('0', inplace=True)
    missing_values = ['0', '-9', '.', 'NA', 'na', 'nan', 'None']
    for col in ['ID', 'Sire', 'Dam']:
        ped[col] = ped[col].astype(str).str.strip()
        ped.loc[ped[col].isin(missing_values), col] = '0'

    if (ped['ID'] == '0').any():
        raise ValueError("系谱 ID 列不能包含缺失值或 0")
    duplicated = ped.loc[ped['ID'].duplicated(), 'ID'].unique().tolist()
    if duplicated:
        preview = ', '.join(duplicated[:5])
        raise ValueError(f"系谱包含重复 ID（示例: {preview}）")
        
    return ped

def renumber_pedigree(ped):
    """
    对系谱进行重编号和排序，确保父母总是排在子女之前。
    这是 Tabular Method 的前提条件。
    """
    log("正在处理系谱 (补全、重编号与排序)...")
    
    # 1. 收集所有个体 ID
    all_ids = set(ped['ID']).union(set(ped['Sire'])).union(set(ped['Dam']))
    if '0' in all_ids:
        all_ids.remove('0')
    
    # 2. 补全缺失的父母记录
    known_ids = set(ped['ID'])
    missing_parents = list(all_ids - known_ids)
    if missing_parents:
        log(f"发现 {len(missing_parents)} 个父母不在 ID 列中，正在补全...")
        missing_df = pd.DataFrame({'ID': missing_parents, 'Sire': '0', 'Dam': '0'})
        ped = pd.concat([missing_df, ped], ignore_index=True)
    
    # 3. 拓扑排序 (基于代数)
    # 将 ID 映射到字典以便快速查找
    ped_dict = ped.set_index('ID').to_dict('index')
    
    # 初始化代数 (0 表示未知或基础群)
    generation = {id_val: -1 for id_val in ped['ID']} # -1 表示未计算
    
    def get_generation(ind_id):
        if ind_id == '0':
            return 0
        if ind_id not in generation: # 应该是 '0' 但不在列表中
            return 0
        if generation[ind_id] != -1:
            return generation[ind_id]
        
        # 递归计算父母代数
        sire_gen = get_generation(ped_dict[ind_id].get('Sire', '0'))
        dam_gen = get_generation(ped_dict[ind_id].get('Dam', '0'))
        
        gen = max(sire_gen, dam_gen) + 1
        generation[ind_id] = gen
        return gen

    # 计算所有个体的代数
    # 为了避免递归深度过深，可以先计算已知父母为 0 的个体
    # 但对于一般规模系谱，递归通常可行。若栈溢出需改用迭代。
    sys.setrecursionlimit(max(sys.getrecursionlimit(), len(ped) + 100))
    
    for ind_id in ped['ID']:
        get_generation(ind_id)
        
    # 将代数添加到 DataFrame
    ped['Generation'] = ped['ID'].map(generation)
    
    # 按代数排序，代数相同时按 ID 排序（为了稳定性）
    ped.sort_values(by=['Generation', 'ID'], inplace=True)
    ped.reset_index(drop=True, inplace=True)
    
    log(f"补全后个体总数: {len(ped)}")
    return ped

def build_a_matrix_tabular(ped):
    """
    使用 Tabular Method 构建 A 矩阵。
    前提：ped 已经过排序（父母在子女之前）。
    """
    n = len(ped)
    # 创建 ID 到 索引 的映射 (0-based)
    id_map = {id_val: i for i, id_val in enumerate(ped['ID'])}
    id_map['0'] = -1 # '0' 表示未知父母
    
    # 将 Sire/Dam 转换为索引
    sires = ped['Sire'].map(id_map).values
    dams = ped['Dam'].map(id_map).values
    
    # 初始化 A 矩阵
    log(f"开始构建 A 矩阵 (大小: {n}x{n})...")
    A = np.zeros((n, n), dtype=np.float64)
    
    # 逐行填充
    # 进度条
    check_points = set(np.linspace(0, n, 11).astype(int))
    
    for i in range(n):
        s = sires[i] # 父亲索引
        d = dams[i]  # 母亲索引
        
        # 1. 计算非对角线元素 A[i, j] (j < i)
        # A[i, j] = 0.5 * (A[s, j] + A[d, j])
        if i > 0:
            if s != -1 and d != -1:
                A[i, :i] = 0.5 * (A[s, :i] + A[d, :i])
            elif s != -1:
                A[i, :i] = 0.5 * A[s, :i]
            elif d != -1:
                A[i, :i] = 0.5 * A[d, :i]
            # 如果父母都未知，则与之前的个体无亲缘关系，保持为 0
            
            # 对称赋值 (虽然最后可以统一做，但这里不做)
            # 为了内存访问连续性，通常只填下三角，最后 A = A + A.T - diag
            # 这里为了逻辑清晰，暂不优化
            A[:i, i] = A[i, :i]
            
        # 2. 计算对角线元素 A[i, i]
        # A[i, i] = 1 + 0.5 * A[s, d] (即 1 + F_i)
        # 只有当父母均已知时，A[s, d] 才可能非零
        if s != -1 and d != -1:
            inbreeding = 0.5 * A[s, d]
        else:
            inbreeding = 0.0
            
        A[i, i] = 1.0 + inbreeding
        
        if (i+1) in check_points:
            log(f"进度: {i+1}/{n}")
            
    return A, ped['ID'].tolist()

def build_d_matrix_from_pedigree(pedigree_df):
    """
    基于系谱构建显性关系矩阵 (D_A)。
    方法: 
    D_A[i,j] 的一种近似或完整计算涉及双亲的亲缘系数。
    对于非近交群体，D_A[i,j] ≈ 0.25 * (A[Sire_i, Sire_j] * A[Dam_i, Dam_j] + A[Sire_i, Dam_j] * A[Dam_i, Sire_j])
    这是最常用的计算公式 (Cockerham, 1954; Henderson, 1985)。
    注意：此公式假设无近交。如果有近交，计算会非常复杂 (需要计算 9 种 IBD 状态)。
    AGHmatrix 的 Amatrix(dominance=TRUE) 通常也使用类似逻辑。
    """
    log("开始构建基于系谱的 D 矩阵 (D_A) ...")
    
    # 1. 先构建 A 矩阵，因为我们需要 A 的值
    # 注意: 这里假设 pedigree_df 已经经过重编号 (0..n-1)
    # 如果没有，需要先重编号。为简单起见，我们重新调用一次完整流程或假设已重编号。
    # 为了稳健性，我们在这里重新构建 A。
    
    # 确保 ID 是字符串
    pedigree_df['ID'] = pedigree_df['ID'].astype(str)
    pedigree_df['Sire'] = pedigree_df['Sire'].astype(str)
    pedigree_df['Dam'] = pedigree_df['Dam'].astype(str)
    
    # 重编号映射
    all_ids = pedigree_df['ID'].values
    id_map = {id_val: i for i, id_val in enumerate(all_ids)}
    id_map['0'] = -1
    
    n = len(all_ids)
    
    # 获取 Sire/Dam 索引
    sires = np.array([id_map.get(s, -1) for s in pedigree_df['Sire']])
    dams = np.array([id_map.get(d, -1) for d in pedigree_df['Dam']])
    
    # 构建 A 矩阵 (我们需要用到它)
    # 这里为了不重复代码，我们应该提取 build_A 的逻辑，但暂时内联以保持独立性
    A = np.zeros((n, n))
    for i in range(n):
        s, d = sires[i], dams[i]
        if s == -1 and d == -1: A[i, i] = 1.0
        elif s != -1 and d != -1: A[i, i] = 1.0 + 0.5 * A[s, d]
        else: A[i, i] = 1.0
        
        if i > 0:
            val_s = A[s, :i] if s != -1 else np.zeros(i)
            val_d = A[d, :i] if d != -1 else np.zeros(i)
            row_vals = 0.5 * (val_s + val_d)
            A[i, :i] = row_vals
            A[:i, i] = row_vals
            
    # 2. 构建 D_A 矩阵
    # 公式: D_ij = 0.25 * (A_sisj * A_didj + A_sidj * A_disj)
    # 同样，如果父母未知 (-1)，对应的 A 值视为 0 (无关)
    
    D = np.zeros((n, n))
    
    # 向量化计算 D
    # 这是一个 O(n^2) 的操作，而且内部还有矩阵索引，会比较慢。
    # 优化: 利用 numpy 的高级索引
    
    # 预处理 A: 增加一行/一列全为 0，代表未知亲本 (-1)
    # 这样我们可以直接用 sires/dams 数组索引，不用判断 -1
    A_extended = np.zeros((n + 1, n + 1))
    A_extended[:n, :n] = A
    # 第 n 行/列是 0 (对应索引 -1，在 python 中 -1 索引是指向最后一个元素)
    # 所以我们需要把未知亲本的索引从 -1 改为 n
    
    sires_idx = sires.copy()
    sires_idx[sires_idx == -1] = n
    
    dams_idx = dams.copy()
    dams_idx[dams_idx == -1] = n
    
    # 批量计算
    # D[i, j] 需要:
    # A[sire[i], sire[j]] -> A_ss
    # A[dam[i], dam[j]]   -> A_dd
    # A[sire[i], dam[j]]  -> A_sd
    # A[dam[i], sire[j]]  -> A_ds
    
    log(f"正在通过矩阵运算计算 D_A (大小 {n}x{n})...")
    
    # 我们可以通过矩阵乘法或切片来加速
    # A_ss = A_extended[np.ix_(sires_idx, sires_idx)] # 这会创建一个 n x n 矩阵
    # 内存警告: 如果 n=3000，n^2=900万，double 占 72MB，完全没问题。
    
    A_ss = A_extended[sires_idx][:, sires_idx]
    A_dd = A_extended[dams_idx][:, dams_idx]
    A_sd = A_extended[sires_idx][:, dams_idx]
    A_ds = A_extended[dams_idx][:, sires_idx]
    
    D = 0.25 * (A_ss * A_dd + A_sd * A_ds)
    
    # 对角线修正: D_ii = 1 (如果是完全近交则不同，但在忽略近交的 D 矩阵定义中，通常设为 1 或计算所得)
    # 标准定义中 D_ii = 1 (对于非近交个体)
    # 实际上公式计算出的 D_ii = 0.25 * (A_ss * A_dd + A_sd * A_ds)
    # 如果父母无关 (A_sd=0) 且非近交 (A_ss=1, A_dd=1), D_ii = 0.25 * (1*1 + 0) = 0.25 ???
    # 等等，系谱显性关系的定义是 "概率系数"。
    # 对于自身，显性关系通常定义为 1。
    # 但根据 Cockerham 公式，它计算的是两个个体拥有相同基因型组合的概率偏差。
    # AGHmatrix 的处理: "The diagonal elements are 1" (通常).
    # 让我们检查一下标准值。如果 i=j, s=s, d=d.
    # D_ii = 0.25 * (A_ss * A_dd + A_sd * A_ds) = 0.25 * ( (1+Fs)(1+Fd) + A_sd^2 )
    # 如果非近交且父母无关: 0.25 * (1*1 + 0) = 0.25.
    # 这似乎不对。通常 D 矩阵对角线应该是 1。
    # 原因: 这是因为 D 矩阵衡量的是显性离差的协方差。
    # 实际上，标准 D 矩阵 (基于 Cockerham) 对角线通常设为 1。
    
    np.fill_diagonal(D, 1.0)
    
    return D, all_ids.tolist()

# ==============================================================================
# Part 2: G 矩阵构建逻辑 (VanRaden Method 1)
# ==============================================================================

def calculate_allele_frequencies(bed_reader, block_size=2048):
    """
    计算每个 SNP 的等位基因频率 (p)。
    """
    num_snps = bed_reader.sid_count
    sum_A1_total = np.zeros(num_snps, dtype=np.float64)
    n_alleles_total = np.zeros(num_snps, dtype=np.int64)
    
    log(f"正在计算 {num_snps} 个 SNP 的等位基因频率...")
    
    for k_start in range(0, num_snps, block_size):
        k_end = min(k_start + block_size, num_snps)
        M_block = bed_reader[:, k_start:k_end].read(dtype=np.float64).val
        nan_mask = np.isnan(M_block)
        n_alleles = 2 * np.sum(~nan_mask, axis=0)
        sum_A1 = np.nansum(M_block, axis=0)
        sum_A1_total[k_start:k_end] = sum_A1
        n_alleles_total[k_start:k_end] = n_alleles
            
    p_values = np.zeros(num_snps, dtype=np.float64)
    valid_mask = n_alleles_total > 0
    p_values[valid_mask] = sum_A1_total[valid_mask] / n_alleles_total[valid_mask]
    p_values[~valid_mask] = 0.5 
    
    return p_values

def build_g_matrix_vanraden(bed_file, bending_val=0.01, block_size=2048):
    """
    使用 VanRaden Method 1 构建 G 矩阵。
    G = Z * Z' / scale
    """
    if 'pysnptools' not in sys.modules:
        log("错误: 未安装 pysnptools，无法处理 PLINK 文件。")
        sys.exit(1)

    bed_reader = Bed(bed_file, count_A1=False)
    num_inds = bed_reader.iid_count
    num_snps = bed_reader.sid_count
    
    log(f"个体数量: {num_inds}, SNP 数量: {num_snps}")
    
    # 1. 计算 p 值
    p_values = calculate_allele_frequencies(bed_reader, block_size)
    
    # 2. 计算缩放因子 2 * sum(p*(1-p))
    scale_val = np.sum(2 * p_values * (1 - p_values))
    log(f"缩放因子 (sum(2p(1-p))): {scale_val}")
    
    # 3. 构建 G 矩阵
    # 由于内存限制，这里使用分块矩阵乘法
    # G = (1/scale) * sum(Z_k * Z_k')
    
    log(f"开始构建 G 矩阵 (个体数: {num_inds})...")
    G = np.zeros((num_inds, num_inds), dtype=np.float64)
    
    for k_start in range(0, num_snps, block_size):
        k_end = min(k_start + block_size, num_snps)
        
        # 读取并标准化
        M_block = bed_reader[:, k_start:k_end].read(dtype=np.float64).val
        p_block = p_values[k_start:k_end]
        
        # 均值填充缺失值: NaNs -> 2p
        # Z = M - 2p
        # M 中 NaN 的位置应设为 2p，这样 Z = 2p - 2p = 0 (即均值)
        
        # 找到 NaN
        nan_mask = np.isnan(M_block)
        
        # 减去期望值 2p
        Z_block = M_block - (2 * p_block)
        
        # 将 NaN 处设为 0 (相当于均值填充)
        Z_block[nan_mask] = 0.0
        
        # 累加 Z * Z'
        G += np.dot(Z_block, Z_block.T)
        
        if (k_start // block_size) % 5 == 0:
            log(f"G 矩阵构建进度: {k_end}/{num_snps} 个 SNP...")
            
    # 缩放
    G /= scale_val
    
    # 4. Bending (解决奇异性)
    if bending_val > 0:
        # 为了与 R 中的 D_G 对比，如果这里也是 D 矩阵，我们应该加扰动
        # 但目前这个函数是 build_g_matrix_vanraden，专门给 G 用的。
        G += np.eye(num_inds) * bending_val
        
    ids = [str(iid) for iid in bed_reader.iid[:, 1]]
    return G, ids

# ==============================================================================
# Part 2.5: D & E 矩阵构建逻辑
# ==============================================================================

def build_d_matrix_vitezica(bed_file, block_size=2048):
    """
    使用 Vitezica Method 构建 D (Dominance) 矩阵。
    """
    # 临时处理 CSV 格式的基因型 (为了 Toy Data 测试)
    if bed_file.endswith('.csv'):
        log("检测到 CSV 格式基因型，切换到 CSV 读取模式...")
        df = pd.read_csv(bed_file)
        # 假设第一列是 ID
        ids = df.iloc[:, 0].astype(str).tolist()
        M = df.iloc[:, 1:].values
        
        n_ind, n_snp = M.shape
        p = np.mean(M, axis=0) / 2.0
        q = 1.0 - p
        
        S = np.sum((2 * p * q) ** 2)
        if S == 0: raise ValueError("S=0")
        
        W = np.zeros_like(M, dtype=float)
        
        # 广播计算
        P_grid = np.tile(p, (n_ind, 1))
        Q_grid = np.tile(q, (n_ind, 1))
        
        mask_0 = (M == 0)
        mask_1 = (M == 1)
        mask_2 = (M == 2)
        
        W[mask_0] = -2 * (P_grid[mask_0] ** 2)
        W[mask_1] = 2 * P_grid[mask_1] * Q_grid[mask_1]
        W[mask_2] = -2 * (Q_grid[mask_2] ** 2)
        
        D = np.dot(W, W.T) / S
        
        # 同样加上微小扰动 (0.001) 以匹配 R 的修改
        D += np.eye(n_ind) * 0.001
        
        return D, ids

    # 正常的 BED 读取逻辑
    bed_reader = Bed(bed_file, count_A1=False)
    num_inds = bed_reader.iid_count
    num_snps = bed_reader.sid_count
    
    log(f"开始构建 D 矩阵 (Vitezica), 个体: {num_inds}, SNP: {num_snps}")
    
    # 1. 计算频率 p
    p_values = calculate_allele_frequencies(bed_reader, block_size)
    q_values = 1.0 - p_values
    
    # 2. 计算缩放因子 S = sum( (2pq)^2 )
    scale_val = np.sum((2 * p_values * q_values) ** 2)
    log(f"D 矩阵缩放因子: {scale_val}")
    
    if scale_val == 0:
        raise ValueError("显性方差分量为零 (S=0)。")

    # 3. 构建 D 矩阵
    D = np.zeros((num_inds, num_inds), dtype=np.float64)
    
    for k_start in range(0, num_snps, block_size):
        k_end = min(k_start + block_size, num_snps)
        
        # 读取 M (0, 1, 2)
        M_block = bed_reader[:, k_start:k_end].read(dtype=np.float64).val
        p_block = p_values[k_start:k_end]
        q_block = q_values[k_start:k_end]
        
        # 扩展维度以进行广播
        # M_block: (n_ind, n_block)
        # p_block: (n_block,)
        
        # 构建显性编码 W
        W_block = np.zeros_like(M_block)
        
        # 利用 numpy 掩码
        # aa (0) -> -2 * p^2
        mask_0 = (M_block == 0)
        
        # 修正: 上面的广播写法可能比较复杂，更简单的:
        P_grid = np.tile(p_block, (num_inds, 1))
        Q_grid = np.tile(q_block, (num_inds, 1))
        
        W_block[mask_0] = -2 * (P_grid[mask_0] ** 2)
        
        # Aa (1) -> 2 * p * q
        mask_1 = (M_block == 1)
        W_block[mask_1] = 2 * P_grid[mask_1] * Q_grid[mask_1]
        
        # AA (2) -> -2 * q^2
        mask_2 = (M_block == 2)
        W_block[mask_2] = -2 * (Q_grid[mask_2] ** 2)
        
        # 处理缺失值 (设为0，即期望值)
        mask_nan = np.isnan(M_block)
        W_block[mask_nan] = 0.0
        
        # D += W * W'
        D += np.dot(W_block, W_block.T)
        
        if (k_start // block_size) % 5 == 0:
            log(f"D 矩阵构建进度: {k_end}/{num_snps} 个 SNP...")
            
    # 缩放
    D /= scale_val
    ids = [str(iid) for iid in bed_reader.iid[:, 1]]
    return D, ids

def build_e_matrix_hadamard(G_matrix):
    """
    使用 Hadamard 积构建 E (Epistatic) 矩阵。
    E = G # G (元素级乘积)
    """
    log("开始构建 E 矩阵 (Hadamard: G # G)...")
    E = G_matrix * G_matrix
    return E

class HMatrixBuilder:
    """
    H 矩阵构建器 (Martini 策略)
    """
    def __init__(self, A, ids_A, G, ids_G):
        self.A = np.asarray(A)
        self.ids_A = [str(v) for v in ids_A]
        self.G = np.asarray(G)
        self.ids_G = [str(v) for v in ids_G]

        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("A 必须是方阵")
        if self.G.ndim != 2 or self.G.shape[0] != self.G.shape[1]:
            raise ValueError("G 必须是方阵")
        if self.A.shape[0] != len(self.ids_A):
            raise ValueError("A 的维度与 ids_A 数量不一致")
        if self.G.shape[0] != len(self.ids_G):
            raise ValueError("G 的维度与 ids_G 数量不一致")
        if len(set(self.ids_A)) != len(self.ids_A):
            raise ValueError("ids_A 中存在重复 ID")
        if len(set(self.ids_G)) != len(self.ids_G):
            raise ValueError("ids_G 中存在重复 ID")
        
    def compute(self, tau=1.0, omega=1.0, use_float32=False, lambda_reg=1e-4):
        """构建 H 矩阵。

        ``lambda_reg`` 只作用于 G22。A22 必须保持为原始 A 的子块，
        否则条件投影与 H 逆公式使用了不同的基准矩阵，数学恒等式不再成立。
        """
        if lambda_reg < 0:
            raise ValueError("lambda_reg 必须大于或等于 0")
        if tau <= 0:
            raise ValueError("tau 必须大于 0")
        log(f"开始构建 H 矩阵 (Martini 逻辑, tau={tau}, omega={omega}, G lambda_reg={lambda_reg})...")

        # 0. 可选的内存优化：降低精度
        out_dtype = np.float32 if use_float32 else np.float64
        A = self.A.astype(out_dtype, copy=False)
        G = self.G.astype(out_dtype, copy=False)
        log(f"输出精度: {np.dtype(out_dtype).name}；子块求逆使用 float64")

        # 1. ID 对齐
        # 找出有基因型的个体 (Common IDs)
        # FIX: 按 A 矩阵顺序排列，确保与公式 H⁻¹ = A⁻¹ + G₂₂⁻¹ - A₂₂⁻¹ 的 common_ids 顺序一致
        g_id_set = set(str(v) for v in self.ids_G)
        common_ids = [str(v) for v in self.ids_A if str(v) in g_id_set]
        if not common_ids:
            raise ValueError("错误: A 矩阵和 G 矩阵之间没有共同的个体 ID！")
            
        # 建立索引映射
        id_map_A = {str(id_val): i for i, id_val in enumerate(self.ids_A)}
        id_map_G = {str(id_val): i for i, id_val in enumerate(self.ids_G)}
        
        # 获取这些个体在 A 和 G 中的索引
        idx_G_in_A = [id_map_A[id_val] for id_val in common_ids]
        idx_G_in_G = [id_map_G[id_val] for id_val in common_ids]
        
        # 找出无基因型的个体 (A-only)
        genotyped_positions = set(idx_G_in_A)
        idx_A_only = [i for i in range(len(self.ids_A)) if i not in genotyped_positions]
        
        log(f"系谱总个体数: {len(self.ids_A)}")
        log(f"有基因型个体数: {len(common_ids)}")
        log(f"无基因型个体数: {len(idx_A_only)}")
        
        # 2. 提取子矩阵
        # A22: 有基因型 x 有基因型
        A22 = np.asarray(A[np.ix_(idx_G_in_A, idx_G_in_A)], dtype=np.float64)
        
        # G22: 对应的基因组关系矩阵
        G22 = np.asarray(G[np.ix_(idx_G_in_G, idx_G_in_G)], dtype=np.float64)
        
        # A12: 无基因型 x 有基因型 (用于投影信息)
        A12 = np.asarray(A[np.ix_(idx_A_only, idx_G_in_A)], dtype=np.float64)
        
        # 3. 矩阵求逆。仅对 G22 加 ridge；A22 保持原始定义。
        n22 = int(A22.shape[0])
        G22_reg = G22 + np.eye(n22, dtype=np.float64) * float(lambda_reg)

        log("正在对 A22 求逆...")
        try:
            c, lower = scipy.linalg.cho_factor(A22, lower=True, check_finite=False)
            A22_inv = scipy.linalg.cho_solve((c, lower), np.eye(n22, dtype=np.float64), check_finite=False)
        except scipy.linalg.LinAlgError as e:
            raise ValueError("A22 不是正定矩阵；请检查系谱、ID 顺序和重复记录") from e

        log("正在对 G22 求逆...")
        try:
            c, lower = scipy.linalg.cho_factor(G22_reg, lower=True, check_finite=False)
            G22_inv = scipy.linalg.cho_solve((c, lower), np.eye(n22, dtype=np.float64), check_finite=False)
        except scipy.linalg.LinAlgError as e:
            raise ValueError("正则化后的 G22 仍不是正定矩阵；请提高 lambda_reg 或检查基因型数据") from e
            
        # 4. 计算 H22 (目标块)
        # H22 = inv(tau * G^-1 + (1-omega) * A22^-1)
        S = tau * G22_inv + (1.0 - omega) * A22_inv
        
        log("正在计算混合逆矩阵 H22...")
        S = 0.5 * (S + S.T)
        try:
            c, lower = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
            H22 = scipy.linalg.cho_solve(
                (c, lower), np.eye(n22, dtype=np.float64), check_finite=False
            )
        except scipy.linalg.LinAlgError as e:
            raise ValueError("混合精度矩阵不是正定矩阵；请检查 tau/omega 参数") from e
            
        # 5. 计算差异 Delta = H22 - A22
        Delta = H22 - A22
        
        # Free up memory immediately
        del H22
        import gc
        gc.collect()
        
        # 6. 计算修正项并组装 H
        # 投影项 Proj = A12 * A22^-1
        log("正在计算修正项并组装 H 矩阵...")
        Proj = A12 @ A22_inv
        
        # Free up memory
        del A12
        del A22_inv
        gc.collect()
        
        # H12_corr = Proj * Delta
        H12_corr = Proj @ Delta
        
        # H11_corr = H12_corr * Proj.T
        H11_corr = H12_corr @ Proj.T
        
        # Free up memory
        del Proj
        gc.collect()
        
        # 开始组装
        H = A.copy()
        
        # 优化：使用 numpy 高级索引直接赋值，避免 meshgrid 生成巨大临时矩阵
        # H[idx_G_in_A, idx_G_in_A] += Delta # 这种写法在 numpy 中可能只会选取对角线
        # 正确的高级索引写法是 H[np.ix_(idx_G_in_A, idx_G_in_A)] += Delta
        
        log("正在应用 H22 修正...")
        # 使用 ix_ 生成开放网格，内存占用极小
        H[np.ix_(idx_G_in_A, idx_G_in_A)] += Delta
        
        # Free up memory
        del Delta
        gc.collect()
        
        if len(idx_A_only) > 0:
            log("正在应用 H12/H21/H11 修正...")
            # 应用 H12 修正 (rows: A_only, cols: G_in_A)
            H[np.ix_(idx_A_only, idx_G_in_A)] += H12_corr
            
            # 应用 H21 修正 (rows: G_in_A, cols: A_only) - Symmetric
            H[np.ix_(idx_G_in_A, idx_A_only)] += H12_corr.T
            
            # Free up memory
            del H12_corr
            gc.collect()
            
            # 应用 H11 修正
            H[np.ix_(idx_A_only, idx_A_only)] += H11_corr
            
            # Free up memory
            del H11_corr
            gc.collect()
            
        # 消除矩阵乘法带来的最后一位非对称，保证下游 Cholesky 可重复。
        H = 0.5 * (H + H.T)
        return H.astype(out_dtype, copy=False), self.ids_A.copy()


def build_hd_matrix(D_A, ids_DA, D_G, ids_DG, tau=1.0, omega=1.0, use_float32=False, lambda_reg=1e-4):
    """
    基于 D_A 和 D_G 构建单步法显性矩阵 H_D。
    其逻辑与 H 相同，只是把 A/G 替换为 D_A/D_G。
    """
    ids_DA = [str(i) for i in ids_DA]
    ids_DG = [str(i) for i in ids_DG]
    builder = HMatrixBuilder(D_A, ids_DA, D_G, ids_DG)
    return builder.compute(tau=tau, omega=omega, use_float32=use_float32, lambda_reg=lambda_reg)


def load_matrix_with_ids(path, matrix_name="matrix"):
    """
    读取 CSV/NPY 矩阵及其配套 IDs。
    CSV 要求首列为行名；NPY 要求存在同名 *_ids.npy 文件。
    """
    if path.endswith('.npy'):
        log(f"Loading {matrix_name} from NPY: {path}")
        matrix = np.load(path)
        ids_path = path.replace('.npy', '_ids.npy')
        if not os.path.exists(ids_path):
            raise FileNotFoundError(f"{matrix_name} 的 NPY 输入缺少配套 IDs 文件: {ids_path}")
        ids = np.load(ids_path).astype(str).tolist()
        return matrix, ids

    log(f"Reading {matrix_name} CSV: {path}")
    df = pd.read_csv(path, index_col=0)
    return df.values, df.index.astype(str).tolist()


def run_matrix_pipeline(
    pedigree_file=None,
    bfile_prefix=None,
    out_prefix='output',
    tau=1.0,
    omega=1.0,
    bending=0.01,
    use_float32=False,
    build_de=True,
    lambda_reg=1e-4,
):
    """
    统一构建流程：A -> D_A -> G -> D_G -> E -> H -> H_D
    """
    if not pedigree_file and not bfile_prefix:
        log("错误: 未指定 pedigree_file 或 plink_prefix。")
        return

    out_dir = os.path.dirname(out_prefix)
    if out_dir and not os.path.exists(out_dir):
        log(f"创建输出目录: {out_dir}")
        os.makedirs(out_dir, exist_ok=True)

    A = None
    ids_A = None
    D_A = None
    ids_DA = None
    G = None
    ids_G = None
    D_G = None
    ids_DG = None

    if pedigree_file and os.path.exists(pedigree_file):
        log("=== 开始构建 A 矩阵 ===")
        ped = load_pedigree(pedigree_file)
        ped = renumber_pedigree(ped)
        A, ids_A = build_a_matrix_tabular(ped)
        save_matrix(A, ids_A, f"{out_prefix}_A.csv")

        log("=== 开始构建 D_A 矩阵 (基于系谱的显性矩阵) ===")
        D_A, ids_DA = build_d_matrix_from_pedigree(ped)
        save_matrix(D_A, ids_DA, f"{out_prefix}_DA.csv")
    elif pedigree_file:
        log(f"警告: 未找到系谱文件 {pedigree_file}，跳过 A/D_A 矩阵构建。")

    if bfile_prefix:
        has_plink = os.path.exists(bfile_prefix + '.bed')
        has_direct = os.path.exists(bfile_prefix)
        if has_plink:
            log("=== 开始构建 G 矩阵 ===")
            G, ids_G = build_g_matrix_vanraden(bfile_prefix, bending_val=bending)
            save_matrix(G, ids_G, f"{out_prefix}_G.csv")
        elif bfile_prefix and not has_direct:
            log(f"警告: 未找到 PLINK 文件 {bfile_prefix}.bed，跳过 G/D_G/E/H/H_D 构建。")

        if build_de and (has_plink or has_direct):
            log("=== 开始构建 D_G 矩阵 (基于基因组的显性矩阵) ===")
            D_G, ids_DG = build_d_matrix_vitezica(bfile_prefix)
            save_matrix(D_G, ids_DG, f"{out_prefix}_DG.csv")

        if build_de and G is not None:
            log("=== 开始构建 E 矩阵 (Epistatic) ===")
            E = build_e_matrix_hadamard(G)
            save_matrix(E, ids_G, f"{out_prefix}_E.csv")

    if A is not None and G is not None:
        log("=== 开始构建 H 矩阵 ===")
        builder = HMatrixBuilder(A, ids_A, G, ids_G)
        H, ids_H = builder.compute(tau=tau, omega=omega, use_float32=use_float32, lambda_reg=lambda_reg)
        save_matrix(H, ids_H, f"{out_prefix}_H.csv")
    else:
        if pedigree_file and bfile_prefix:
            log("跳过 H 矩阵构建 (需要同时成功生成 A 和 G)。")

    if build_de and D_A is not None and D_G is not None:
        log("=== 开始构建 H_D 矩阵 (单步法显性矩阵) ===")
        H_D, ids_HD = build_hd_matrix(
            D_A, ids_DA, D_G, ids_DG, tau=tau, omega=omega, use_float32=use_float32, lambda_reg=lambda_reg
        )
        save_matrix(H_D, ids_HD, f"{out_prefix}_HD.csv")
    elif build_de and pedigree_file and bfile_prefix:
        log("跳过 H_D 矩阵构建 (需要同时成功生成 D_A 和 D_G)。")

# ==============================================================================
# Main Entry Point
# ==============================================================================

def run_from_config():
    """
    直接从 CONFIG 字典运行构建流程。
    """
    log("=== 使用脚本内部配置 (CONFIG) 运行 ===")
    
    run_matrix_pipeline(
        pedigree_file=CONFIG.get('pedigree_file'),
        bfile_prefix=CONFIG.get('plink_prefix'),
        out_prefix=CONFIG.get('out_prefix', 'output'),
        tau=CONFIG.get('tau', 1.0),
        omega=CONFIG.get('omega', 1.0),
        bending=CONFIG.get('bending', 0.01),
        use_float32=bool(CONFIG.get('use_float32', False)),
        build_de=bool(CONFIG.get('build_DE', True)),
        lambda_reg=CONFIG.get('lambda_reg', 1e-4),
    )

def save_matrix(matrix, ids, filename):
    """
    Save matrix to file. Supports CSV and NPY.
    If NPY, saves matrix to filename and IDs to filename_ids.npy
    """
    if filename.endswith('.npy'):
        log(f"Saving matrix to NPY: {filename}")
        np.save(filename, matrix)
        ids_file = filename.replace('.npy', '_ids.npy')
        log(f"Saving IDs to NPY: {ids_file}")
        np.save(ids_file, ids)
    else:
        # Default to CSV
        log(f"Saving matrix to CSV: {filename}")
        pd.DataFrame(matrix, index=ids, columns=ids).to_csv(filename)

def main():
    # 检查配置是否启用
    if CONFIG.get('enabled', False):
        run_from_config()
        return

    parser = argparse.ArgumentParser(description="Unified Matrix Builder (A, D_A, G, D_G, E, H, H_D)")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Command: build_A
    parser_a = subparsers.add_parser("build_A", help="Construct Pedigree (A) Matrix")
    parser_a.add_argument("--pedigree", required=True, help="Path to pedigree file (ID Sire Dam)")
    parser_a.add_argument("--out", required=True, help="Output file path (.csv or .npy)")
    
    # Command: build_G
    parser_g = subparsers.add_parser("build_G", help="Construct Genomic (G) Matrix")
    parser_g.add_argument("--bfile", required=True, help="PLINK binary prefix (without extension)")
    parser_g.add_argument("--out", required=True, help="Output file path (.csv or .npy)")
    parser_g.add_argument("--bending", type=float, default=0.01, help="Bending value for invertibility (default 0.01)")

    # Command: build_DA
    parser_da = subparsers.add_parser("build_DA", help="Construct Pedigree Dominance Matrix (D_A)")
    parser_da.add_argument("--pedigree", required=True, help="Path to pedigree file (ID Sire Dam)")
    parser_da.add_argument("--out", required=True, help="Output file path (.csv or .npy)")
    
    # Command: build_H
    parser_h = subparsers.add_parser("build_H", help="Construct Single-Step (H) Matrix")
    parser_h.add_argument("--amatrix", required=True, help="Path to A matrix CSV/NPY")
    parser_h.add_argument("--gmatrix", required=True, help="Path to G matrix CSV/NPY")
    parser_h.add_argument("--out", required=True, help="Output file path (.csv or .npy)")
    parser_h.add_argument("--tau", type=float, default=1.0, help="Tau scaling factor (default 1.0)")
    parser_h.add_argument("--omega", type=float, default=1.0, help="Omega weight (default 1.0)")
    parser_h.add_argument("--use_float32", action='store_true', help="Use float32 to save memory")
    parser_h.add_argument("--lambda-reg", type=float, default=1e-4, help="Non-negative ridge applied to G22 (default 1e-4)")

    # Command: build_D
    parser_d = subparsers.add_parser("build_D", help="Construct Dominance (D) Matrix")
    parser_d.add_argument("--bfile", required=True, help="PLINK binary prefix (without extension)")
    parser_d.add_argument("--out", required=True, help="Output file path (.csv or .npy)")

    # Command: build_HD
    parser_hd = subparsers.add_parser("build_HD", help="Construct Single-Step Dominance Matrix (H_D)")
    parser_hd.add_argument("--damatrix", required=True, help="Path to D_A matrix CSV/NPY")
    parser_hd.add_argument("--dgmatrix", required=True, help="Path to D_G matrix CSV/NPY")
    parser_hd.add_argument("--out", required=True, help="Output file path (.csv or .npy)")
    parser_hd.add_argument("--tau", type=float, default=1.0, help="Tau scaling factor (default 1.0)")
    parser_hd.add_argument("--omega", type=float, default=1.0, help="Omega weight (default 1.0)")
    parser_hd.add_argument("--use_float32", action='store_true', help="Use float32 to save memory")
    parser_hd.add_argument("--lambda-reg", type=float, default=1e-4, help="Non-negative ridge applied to D_G block (default 1e-4)")
    
    # Command: build_E
    parser_e = subparsers.add_parser("build_E", help="Construct Epistasis (E) Matrix")
    parser_e.add_argument("--gmatrix", required=True, help="Path to G matrix CSV/NPY")
    parser_e.add_argument("--out", required=True, help="Output file path (.csv or .npy)")
    
    # Command: run_smart
    parser_smart = subparsers.add_parser("run_smart", help="Smart build: automatically detects input file types and builds appropriate matrices")
    parser_smart.add_argument("--input", nargs='+', required=True, help="List of input files (pedigree.txt, plink_prefix, etc.)")
    parser_smart.add_argument("--out_prefix", required=True, help="Output file prefix")
    parser_smart.add_argument("--tau", type=float, default=1.0, help="Tau scaling factor for H (default 1.0)")
    parser_smart.add_argument("--omega", type=float, default=1.0, help="Omega weight for H (default 1.0)")
    parser_smart.add_argument("--bending", type=float, default=0.01, help="Bending value for G (default 0.01)")
    parser_smart.add_argument("--use_float32", action='store_true', help="Use float32 to save memory")
    parser_smart.add_argument("--lambda-reg", type=float, default=1e-4, help="Non-negative ridge for H/H_D genomic blocks (default 1e-4)")

    # Command: run_all
    parser_all = subparsers.add_parser("run_all", help="Build A, D_A, G, D_G, E, H and H_D in one run")
    parser_all.add_argument("--pedigree", required=True, help="Path to pedigree file (ID Sire Dam)")
    parser_all.add_argument("--bfile", required=True, help="PLINK binary prefix (without extension)")
    parser_all.add_argument("--out_prefix", required=True, help="Output file prefix")
    parser_all.add_argument("--tau", type=float, default=1.0, help="Tau scaling factor for H/H_D (default 1.0)")
    parser_all.add_argument("--omega", type=float, default=1.0, help="Omega weight for H/H_D (default 1.0)")
    parser_all.add_argument("--bending", type=float, default=0.01, help="Bending value for G (default 0.01)")
    parser_all.add_argument("--use_float32", action='store_true', help="Use float32 to save memory")
    parser_all.add_argument("--lambda-reg", type=float, default=1e-4, help="Non-negative ridge for H/H_D genomic blocks (default 1e-4)")

    args = parser.parse_args()
    
    if args.command == "build_A":
        ped = load_pedigree(args.pedigree)
        ped = renumber_pedigree(ped)
        A, ids = build_a_matrix_tabular(ped)
        save_matrix(A, ids, args.out)
        
    elif args.command == "build_G":
        G, ids = build_g_matrix_vanraden(args.bfile, bending_val=args.bending)
        save_matrix(G, ids, args.out)

    elif args.command == "build_DA":
        ped = load_pedigree(args.pedigree)
        ped = renumber_pedigree(ped)
        D_A, ids = build_d_matrix_from_pedigree(ped)
        save_matrix(D_A, ids, args.out)
        
    elif args.command == "build_H":
        # Load A
        if args.amatrix.endswith('.npy'):
            log(f"Loading A matrix from NPY: {args.amatrix}")
            A = np.load(args.amatrix)
            ids_A = np.load(args.amatrix.replace('.npy', '_ids.npy')).astype(str).tolist()
        else:
            log(f"Reading A matrix CSV: {args.amatrix}")
            df_A = pd.read_csv(args.amatrix, index_col=0)
            A = df_A.values
            ids_A = df_A.index.astype(str).tolist()
        
        # Load G
        if args.gmatrix.endswith('.npy'):
            log(f"Loading G matrix from NPY: {args.gmatrix}")
            G = np.load(args.gmatrix)
            ids_G = np.load(args.gmatrix.replace('.npy', '_ids.npy')).astype(str).tolist()
        else:
            log(f"Reading G matrix CSV: {args.gmatrix}")
            df_G = pd.read_csv(args.gmatrix, index_col=0)
            G = df_G.values
            ids_G = df_G.index.astype(str).tolist()
        
        builder = HMatrixBuilder(A, ids_A, G, ids_G)
        H, ids_H = builder.compute(tau=args.tau, omega=args.omega, use_float32=args.use_float32, lambda_reg=args.lambda_reg)
        save_matrix(H, ids_H, args.out)

    elif args.command == "build_D":
        log(f"Building D matrix from: {args.bfile}")
        D, ids = build_d_matrix_vitezica(args.bfile)
        save_matrix(D, ids, args.out)

    elif args.command == "build_HD":
        D_A, ids_DA = load_matrix_with_ids(args.damatrix, matrix_name="D_A matrix")
        D_G, ids_DG = load_matrix_with_ids(args.dgmatrix, matrix_name="D_G matrix")
        H_D, ids_HD = build_hd_matrix(
            D_A, ids_DA, D_G, ids_DG, tau=args.tau, omega=args.omega, use_float32=args.use_float32, lambda_reg=args.lambda_reg
        )
        save_matrix(H_D, ids_HD, args.out)

    elif args.command == "build_E":
        # Load G
        if args.gmatrix.endswith('.npy'):
            log(f"Loading G matrix from NPY: {args.gmatrix}")
            G = np.load(args.gmatrix)
            ids = np.load(args.gmatrix.replace('.npy', '_ids.npy')).astype(str).tolist()
        else:
            log(f"Reading G matrix CSV: {args.gmatrix}")
            df_G = pd.read_csv(args.gmatrix, index_col=0)
            G = df_G.values
            ids = df_G.index.astype(str).tolist()
        
        E = build_e_matrix_hadamard(G)
        save_matrix(E, ids, args.out)

        
    elif args.command == "run_all":
        run_matrix_pipeline(
            pedigree_file=args.pedigree,
            bfile_prefix=args.bfile,
            out_prefix=args.out_prefix,
            tau=args.tau,
            omega=args.omega,
            bending=args.bending,
            use_float32=args.use_float32,
            build_de=True,
            lambda_reg=args.lambda_reg,
        )

    elif args.command == "run_smart":
        pedigree_file = None
        bfile_prefix = None
        
        # 智能检测输入文件类型
        for f in args.input:
            if f.endswith('.bed') or f.endswith('.bim') or f.endswith('.fam'):
                # 假设这是 PLINK 文件前缀
                prefix = os.path.splitext(f)[0]
                if bfile_prefix and bfile_prefix != prefix:
                    log(f"警告: 检测到多个 PLINK 文件前缀 ({bfile_prefix}, {prefix})，使用第一个。")
                else:
                    bfile_prefix = prefix
            elif f.endswith('.txt') or f.endswith('.ped') or f.endswith('.csv'):
                # 假设这是系谱文件 (简单启发式)
                # 可以尝试读取前几行来验证是否像系谱
                pedigree_file = f
            # 如果输入的是没有扩展名的字符串，检查是否存在对应的 .bed/.bim/.fam
            elif os.path.exists(f + '.bed') and os.path.exists(f + '.bim') and os.path.exists(f + '.fam'):
                bfile_prefix = f
            elif os.path.exists(f):
                # 假设是系谱文件
                pedigree_file = f
        
        if not pedigree_file and not bfile_prefix:
            log("错误: 无法识别输入文件类型。请提供有效的系谱文件 (.txt/.csv) 或 PLINK 文件 (.bed/.bim/.fam)。")
            sys.exit(1)
            
        log(f"检测到的输入: 系谱文件={pedigree_file}, PLINK前缀={bfile_prefix}")
        
        run_matrix_pipeline(
            pedigree_file=pedigree_file,
            bfile_prefix=bfile_prefix,
            out_prefix=args.out_prefix,
            tau=args.tau,
            omega=args.omega,
            bending=args.bending,
            use_float32=args.use_float32,
            build_de=True,
            lambda_reg=args.lambda_reg,
        )

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
