# Quantitative Genetics Matrix Toolkit（qgmatrix）

[English](README.en.md) | 简体中文

qgmatrix 是一个数量遗传学关系矩阵工具包。它从系谱和基因型数据构建七类关系矩阵，提供精确的稠密矩阵求逆，以及 CG/PCG 线性系统求解。全部计算在 CPU 上完成，数值内核调用 NumPy/SciPy 链接的 BLAS/LAPACK。

## 功能总览

| 矩阵/功能 | 输入 | 方法 | 输出维度 |
|---|---|---|---|
| A：系谱加性关系矩阵 | 三列系谱（ID、父亲、母亲） | Tabular method，含近交系数递推 | n_ped × n_ped |
| D_A：系谱显性关系矩阵 | 系谱 | 基于双亲加性关系的显性近似 | n_ped × n_ped |
| G：基因组加性关系矩阵 | PLINK BED/BIM/FAM | VanRaden Method 1 | n_geno × n_geno |
| D_G：基因组显性关系矩阵 | PLINK 或基因型 CSV | Vitezica 显性编码 | n_geno × n_geno |
| E：加性 × 加性上位性矩阵 | G | 逐元素乘积 `G * G` | 与 G 相同 |
| H：单步加性关系矩阵 | A、G 及各自 ID | Martini 分块公式 | 与 A 相同 |
| H_D：单步显性关系矩阵 | D_A、D_G 及各自 ID | 复用 H 的分块构建器 | 与 D_A 相同 |
| A⁻¹ | 系谱 | Henderson 直接构造 | n_ped × n_ped |
| D_A⁻¹ | 系谱 | 全同胞类压缩或 Cholesky | n_ped × n_ped |
| G⁻¹ | PLINK | Cholesky 或 Woodbury | n_geno × n_geno |
| D_G⁻¹ | PLINK 或 CSV | Cholesky 或 Woodbury | n_geno × n_geno |
| H⁻¹ / H_D⁻¹ | 分量矩阵及可选分量逆 | 分块精度恒等式直接组装 | 与系谱分量相同 |
| 任意矩阵的逆 | CSV/NPY/NPZ 矩阵 | Cholesky（可选伪逆） | 与输入相同 |
| CG / PCG | `matvec(v)`、右端项 b | 共轭梯度 / 预条件共轭梯度 | 解向量 x |

说明：

- `n_ped` 包括程序补全的缺失父母。
- D_A 的定义忽略近交对显性关系的完整影响，不应作为任意近交群体下的精确显性协方差。
- CG/PCG 求解 `Kx = b`，不构建完整 `K⁻¹`。只需要解向量时优先用它；下游明确需要完整逆矩阵时才导出。
- 所有矩阵以稠密 float64 形式驻留内存。G/D_G 的 SNP 读取分块进行，但最终仍保存完整 n×n 矩阵。

## 安装

需要 Python 3.10 及以上。核心安装不含 PLINK 读取器，构建 G/D_G 时再安装 `plink` extra：

```bash
# 从仓库安装
python -m pip install .

# 含 PLINK 支持的开发安装
python -m pip install -e ".[plink,test]"
```

| 用途 | 依赖 |
|---|---|
| 求逆与求解（`qgmatrix.linalg`） | NumPy、SciPy |
| 系谱矩阵、I/O、统一 CLI | 另需 pandas（核心安装自动包含） |
| PLINK 后端的 G/D_G | 另需 `pysnptools`（`plink` extra） |

安装后可执行 `qgmatrix --help`，或用等价的 `python -m qgmatrix --help`。

## 输入格式

### 系谱

前三列为 `ID Sire Dam`，空白或逗号分隔，无表头。未知父母记为 `0`。ID 按字符串处理，不要把 `0` 用作真实个体 ID：

```text
1 0 0
2 0 0
3 1 2
4 1 2
```

程序会补全未在 ID 列出现的父母，并按世代、ID 排序，因此输出顺序可能不同于原文件。关联下游表型时应使用输出 ID，不要按原文件行号。

注意：SIMER 生成的 `.ped` 可能带 `index sir dam` 表头，需在副本中删除表头后再用。这里的系谱文件也不同于 PLINK 含基因型的文本 `.ped`。

### 基因型

PLINK 二进制文件三件套，命令行传前缀（不含扩展名）：

```text
data/geno.bed
data/geno.bim
data/geno.fam
```

- 读取 0/1/2 剂量，缺失记为 NaN，取 FAM 的 IID 作为输出 ID；IID 需跨家系唯一。
- 输入剂量必须是 `0/1/2/缺失`；全缺失位点会被排除，数据无多态信息时报错。
- 标记质量控制（MAF、call rate、HWE 等）应在上游完成。
- D_G 另接受 CSV 输入：首列为 ID，其余列为剂量，首行可为列名。文本 ID（如 `001`、`NA`）按原样保留。

### 输出格式

| 格式 | 文件 | 适用 |
|---|---|---|
| CSV | `A.csv`（首列行 ID，表头列 ID） | 小矩阵人工检查、文本互操作 |
| NPY | `A.npy` + `A_ids.npy` | 数值交换 |
| NPZ | `A.npz` | 归档与复用（默认推荐） |

NPZ 单文件保存矩阵、ID 和元数据（矩阵类型、构建参数、来源指纹、逆矩阵诊断），加载时会核验。CSV/NPY 不含元数据。三种格式读取时都会检查矩阵与 ID 的一致性。

## 命令行用法

以下示例假定系谱为 `data/pedigree.txt`，PLINK 前缀为 `data/geno`。单矩阵命令不自动创建输出目录。

### 构建单个矩阵

```bash
mkdir -p output

qgmatrix build_A --pedigree data/pedigree.txt --out output/A.npz
qgmatrix build_DA --pedigree data/pedigree.txt --out output/DA.npz
qgmatrix build_G --bfile data/geno --bending 0.01 --out output/G.npz
qgmatrix build_DG --bfile data/geno --bending 0.01 --out output/DG.npz
qgmatrix build_E --gmatrix output/G.npz --out output/E.npz

qgmatrix build_H \
  --amatrix output/A.npz --gmatrix output/G.npz \
  --tau 1.0 --omega 1.0 --out output/H.npz

qgmatrix build_HD \
  --damatrix output/DA.npz --dgmatrix output/DG.npz \
  --tau 1.0 --omega 1.0 --out output/HD.npz
```

### 构建专用逆矩阵

```bash
qgmatrix build_A_inverse --pedigree data/pedigree.txt --out output/A_inverse.npz

qgmatrix build_DA_inverse \
  --pedigree data/pedigree.txt --method auto \
  --lambda-reg 0 --fallback raise --out output/DA_inverse.npz

qgmatrix build_G_inverse \
  --bfile data/geno --bending 0.01 --lambda-reg 0 \
  --method auto --out output/G_inverse.npz

qgmatrix build_DG_inverse \
  --genotype data/geno --bending 0.01 --lambda-reg 0 \
  --method auto --out output/DG_inverse.npz

qgmatrix build_H_inverse \
  --amatrix output/A.npz --gmatrix output/G.npz \
  --ainverse output/A_inverse.npz --ginverse output/G_inverse.npz \
  --tau 1.0 --omega 1.0 --out output/H_inverse.npz

qgmatrix build_HD_inverse \
  --damatrix output/DA.npz --dgmatrix output/DG.npz \
  --dainverse output/DA_inverse.npz --dginverse output/DG_inverse.npz \
  --tau 1.0 --omega 1.0 --out output/HD_inverse.npz
```

`build_H_inverse`/`build_HD_inverse` 的可选分量逆文件可省略，缺失分量会用严格 Cholesky 现场计算。传入分量逆时必须与输入矩阵对应（按来源指纹核验）；只有确认过来源的旧产物或裸数组才用 `--trust-provided-inverses` 显式放行。

### 一次构建全部矩阵

```bash
qgmatrix run_all \
  --pedigree data/pedigree.txt \
  --bfile data/geno \
  --out_prefix output/matrix \
  --output-format npz \
  --bending 0.01 --dg-bending 0 \
  --tau 1.0 --omega 1.0
```

输出为 `matrix_A.npz`、`matrix_DA.npz`、`matrix_G.npz`、`matrix_DG.npz`、`matrix_E.npz`、`matrix_H.npz`、`matrix_HD.npz`。`--output-format` 可选 `csv`、`npy`、`npz`。

`run_smart` 按扩展名自动识别输入类型：

```bash
qgmatrix run_smart --input data/pedigree.txt data/geno.bed \
  --out_prefix output/matrix --output-format npz
```

明确知道输入类型时优先用 `run_all` 或单矩阵命令。

### 求逆任意已保存矩阵

```bash
qgmatrix invert \
  --matrix output/A.npz \
  --out output/A_inverse.npz \
  --lambda_reg 0 --fallback raise --max-residual 1e-8
```

查看全部参数：`qgmatrix --help`，或 `qgmatrix build_H --help`。

## Python API 用法

### 构建、保存、求逆

```python
from qgmatrix import (
    build_a,
    build_g,
    build_h,
    load_relationship_matrix,
)

A = build_a("data/pedigree.txt", output_path="output/A.npz")
G = build_g("data/geno", bending_val=0.01, output_path="output/G.npz")
H = build_h(A, G, tau=1.0, omega=1.0, output_path="output/H.npz")

# 对已保存的矩阵求逆
A_loaded = load_relationship_matrix("output/A.npz")
A_inv = A_loaded.inverse(output_path="output/A_inverse.npz")
print(A_inv.diagnostics.method, A_inv.diagnostics.residual_max)
```

构建函数返回 `RelationshipMatrix` 对象，带 `matrix`、`ids`、`kind`、`metadata` 与诊断信息；`save()` 输出 CSV/NPY/NPZ，`as_tuple()` 返回传统 `(matrix, ids)` 二元组。

低层函数（`qgmatrix.pedigree`、`qgmatrix.genomic` 及兼容层 `build_all_matrices`）返回 `(matrix, ids)` 二元组，适合嵌入已有脚本。

### 从 PLINK 直接构建 G⁻¹

已保存的 G 不含基因型因子，只能走通用稠密求逆。从 PLINK 前缀构建时可以走 Woodbury 路径：

```python
from qgmatrix import build_g_inverse

G_inv = build_g_inverse(
    "data/geno",
    bending_val=0.01,
    lambda_reg=0.0,
    inverse_method="auto",
    output_path="output/G_inverse.npz",
)
print(G_inv.metadata["selection_reason"])
```

设 `Z` 为中心化基因型矩阵，`s = sum(2p(1-p))`，总 ridge `δ = bending_val + lambda_reg`，求逆目标与 Woodbury 形式为：

$$
G_\delta=\frac{ZZ^\mathsf T}{s}+\delta I_n,
\qquad
G_\delta^{-1}=\frac{1}{\delta}\left[I_n-Z\left(Z^\mathsf TZ+s\delta I_q\right)^{-1}Z^\mathsf T\right].
$$

方法选择规则（`auto`）：`δ = 0` 时无精确逆（样本中心化的 G 奇异），直接报错；`δ > 0` 且 `2q < n` 选 Woodbury，否则选 Cholesky。Cholesky 工作量 O(n³)，Woodbury 为 O(n²q + nq² + q³)，其中 q 是中心化后非零的标记列数。

### CG / PCG 求解线性系统

```python
import numpy as np
from qgmatrix.linalg import (
    cg_solve,
    jacobi_precond_from_diag,
    pcg_solve,
    relative_residual,
)

K = np.array([[2.0, 1.0], [1.0, 2.0]])
b = np.array([1.0, 2.0])
precond = jacobi_precond_from_diag(np.diag(K))

x, iterations, reported = pcg_solve(
    lambda v: K @ v, b, precond, tol=1e-10, max_iter=100,
)
print(relative_residual(K, x, b))
```

两种方法要求算子对称正定。返回 `(x, 迭代次数, 相对残差)`；结束后应独立核对真实残差。

## 主要参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `bending_val` / `--bending` | G 为 0.01，D_G 为 0 | 构建后加 `bending × I` 对角扰动 |
| `lambda_reg` / `--lambda-reg` | 0 | 求逆时额外加入的 ridge；与 bending 相加构成总 ridge |
| `inverse_method` / `--method` | `auto` | `auto`/`cholesky`/`woodbury`（D_A⁻¹ 另有 `full_sib`） |
| `tau` / `--tau` | 1.0 | H/H_D 中基因组块逆的权重 |
| `omega` / `--omega` | 1.0 | H/H_D 中系谱块逆的权重 |
| `max_residual` / `--max-residual` | 1e-8 | 逆矩阵质量门（identity 残差的最大元素与 `Frobenius/sqrt(n)` 同时受限） |
| `fallback` / `--fallback` | `raise` | Cholesky 失败时的行为；`pinv` 显式请求 Moore–Penrose 伪逆 |
| `block_size` / `--block-size` | 2048 | G/D_G 每次读取的 SNP 数 |
| `--use_float32` | 关闭 | H/H_D 使用 float32 工作矩阵 |
| `--output-format` | `csv` | 流水线统一输出格式 |

数值提示：`max_residual` 是质量门，不是容错旋钮。病态矩阵即使分解成功也可能被残差门拒绝，此时应先检查数据质量与条件数、考虑增加 ridge，审阅诊断后再放宽阈值。float32 输入通常需要更宽的阈值，具体按返回的残差诊断确定。

## 性能与内存

- 单个 n×n float64 矩阵占约 `8·n²` 字节：10,000² 约 0.8 GB，30,000² 约 7.2 GB。实际峰值更高，输入、分解、逆与中间量会同时存在。
- 稠密求逆的输出本身就是 n² 个值，无法低于该下界。只需要 `K⁻¹b` 时，用 `pcg_solve` 配合 `matvec`，不要生成完整逆。
- BLAS 阶段（G/D_G 构建、Cholesky）受线程数影响，多核机器上用 `OPENBLAS_NUM_THREADS` 与 `OMP_NUM_THREADS` 控制。多路 aarch64 服务器上建议先用 `benchmark/thread_sweep.py` 扫描确定合适的线程数。
- ARM 服务器跑 n ≥ 2×10⁴ 的大矩阵前，检查透明大页：`cat /sys/kernel/mm/transparent_hugepage/enabled`，期望 `[always]`。默认 `madvise` 时跨步写密集的阶段会明显偏慢；有权限时可临时启用、任务结束后恢复，操作步骤见 `docs/performance-2026-11.md`。

### 可选原生内核

系谱递推、Henderson A⁻¹ 组装、`TDT'` 算子与全同胞展开四个串行热点提供可选 C 内核。未编译时自动使用等价的 NumPy 实现，安装与日常使用不依赖它。需要在目标机器上现场编译，同一份源码适用于 x86-64 与 aarch64：

```bash
bash scripts/build_native.sh
python -c "from qgmatrix import _accel; print(_accel.native_status())"
```

发布 wheel 始终是纯 Python，C 内核不进入发布包。

## 在 HPC 集群上运行

以 HPC4 为例（经 HOM03 登录节点提交 Slurm 作业）。将模板保存为 `smoke.sbatch`，按需调整分区、核数、内存与时限：

```bash
#!/usr/bin/env bash
#SBATCH --job-name=qgmatrix
#SBATCH --partition=het01
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
source /opt/Modules/current/init/bash
module purge
module load ifblup
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$SLURM_SUBMIT_DIR"

qgmatrix build_A --pedigree data/pedigree.txt --out output/A.npz
```

提交与查看：

```bash
sbatch smoke.sbatch
squeue -u "$USER"
sacct -X -j <作业号> -o JobID,State,Elapsed,ExitCode
```

日志写在提交目录的 `slurm-<名称>-<作业号>.out/.err`。每个作业内重新初始化 Modules；不要在登录 shell 运行长计算。

## 仓库结构

```text
qgmatrix/            主包（构建、求逆、I/O、CLI、provenance）
├── api.py           带标签的高级 API（RelationshipMatrix）
├── pedigree.py      系谱读取与 A/D_A
├── genomic.py       G/D_G/E 与标记统计
├── additive_inverse.py / pedigree_inverse.py   A⁻¹、D_A⁻¹
├── genomic_inverse.py / dominance_inverse.py   G⁻¹、D_G⁻¹
├── single_step.py / single_step_inverse.py     H、H_D 及其逆
├── linalg.py        通用求逆、CG/PCG、残差指标
├── io.py            CSV/NPY/NPZ 读写
├── cli.py           命令行入口
├── _accel.py        可选原生内核加载器
└── _native/         C 内核源码
benchmark/           基准脚本
tests/               测试套件
build_all_matrices.py / matrix_inverse.py   旧脚本兼容入口
docs/                补充文档
```
