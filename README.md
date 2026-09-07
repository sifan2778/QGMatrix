# HPmatrix：关系矩阵构建与线性系统求解

HPmatrix 将系谱与基因型关系矩阵的构建、稠密矩阵求逆、CG/PCG 线性系统求解整合为 Python 脚本与函数接口。本 README 用于团队交接，说明当前实现的架构、数据约定、运行方法和验证边界。

**维护者：陈思凡 · 文档更新：2026-09-07**

> 当前交接状态：研究代码整合版。普通小样本公式检查与内置求逆自检通过；输入处理、H/H_D 正则化及基准测试仍有待修复事项，详见第 9 节。目录名中的 `verified` 不表示所有输入和边界场景均已验证。

## 1. 功能与适用范围

| 矩阵/功能 | 输入 | 方法 | 输出维度 |
|---|---|---|---|
| A：系谱加性关系矩阵 | 个体、父亲、母亲三列系谱 | Tabular method，包含加性近交系数递推 | n_ped × n_ped |
| D_A：系谱显性关系矩阵 | 已补全并排序的系谱 | 基于双亲加性关系的显性近似，对角线固定为 1 | n_ped × n_ped |
| G：基因组加性关系矩阵 | PLINK BED/BIM/FAM | VanRaden Method 1，可加对角扰动 | n_geno × n_geno |
| D_G：基因组显性关系矩阵 | PLINK；另有实验性 CSV 分支 | Vitezica 显性编码 | n_geno × n_geno |
| E：加性 × 加性上位性关系矩阵 | G | Hadamard 积，即逐元素 `G * G` | 与 G 相同 |
| H：单步加性关系矩阵 | A、G 及各自 ID | Martini 分块构建 | 与 A 相同 |
| H_D：单步显性关系矩阵 | D_A、D_G 及各自 ID | 复用 H 的分块构建器 | 与 D_A 相同 |
| 完整逆矩阵 | 数值矩阵 K | Cholesky；当前实现失败后回退到伪逆 | 与 K 相同 |
| CG / PCG | `matvec(v)`、右端项 b | 共轭梯度 / 预条件共轭梯度 | 解向量 x |

`n_ped` 包括程序补全的缺失父母。D_A 的当前定义忽略近交对显性关系的完整影响，不应作为任意近交群体下的精确显性协方差实现。

**CG/PCG 解决的是 `Kx = b`，不直接构建完整 `K⁻¹`。** 只需要预测或求解线性系统时，优先考虑求解向量；只有下游明确需要完整逆矩阵时才导出它。

当前矩阵构建和直接求逆采用 CPU NumPy/SciPy 稠密运算，没有实现 GPU 后端。G/D_G 的 SNP 读取会分块，但最终仍在内存中保存完整 n×n 矩阵。

## 2. 代码架构

```mermaid
flowchart TD
    PED[三列系谱] --> LOAD[load_pedigree]
    LOAD --> SORT[renumber_pedigree: 补全父母与拓扑排序]
    SORT --> A[A 矩阵]
    SORT --> DA[D_A 矩阵]
    BED[PLINK BED/BIM/FAM] --> FREQ[分块读取与等位基因频率]
    FREQ --> G[G 矩阵]
    FREQ --> DG[D_G 矩阵]
    G --> E[E = G 逐元素平方]
    A --> H[HMatrixBuilder: ID 对齐与分块计算]
    G --> H
    DA --> HD[build_hd_matrix: 复用 HMatrixBuilder]
    DG --> HD
    A --> SAVE[save_matrix: 数组与 ID]
    DA --> SAVE
    G --> SAVE
    DG --> SAVE
    E --> SAVE
    H --> SAVE
    HD --> SAVE
    SAVE --> INV[matrix_inverse: 完整逆 / CG / PCG]
```

代码按三个职责层组织：

1. **构建层 `build_all_matrices.py`**：数据读取、系谱整理、七类矩阵、ID 对齐、保存和命令行入口。
2. **求解层 `matrix_inverse.py`**：可独立导入的求逆与迭代求解函数，以及残差指标、内置自检。不负责读取业务数据。
3. **实验层**：生成模拟数据、比较 Python/R 耗时与内存、批量导出逆矩阵、生成 Word 报告。该层仍依赖原作者的目录与环境配置。

### 2.1 文件职责

```text
HPmatrix_verified/
├── build_all_matrices.py          # 构建核心、Python API 和 CLI
├── matrix_inverse.py              # 求逆、CG/PCG、残差与自检
├── run_benchmark.py               # 矩阵构建性能比较：HPmatrix / AGHmatrix
├── run_inverse_benchmark.py       # 求逆性能比较：HPmatrix / R solve()
├── save_inverse_matrices.py       # 固定十组数据的批量逆矩阵导出
├── generate_benchmark_data.R      # SIMER 模拟数据生成
├── generate_report.py            # 英文 Word 性能报告
├── generate_report_cn.py         # 中文 Word 性能报告
├── *.sbatch                      # 历史集群提交脚本，使用前需更新
├── benchmark_data/               # 大型模拟输入，通常不纳入源码提交
├── benchmark_results/            # 汇总、临时矩阵、报告与逆矩阵
├── benchmark_results_perf/       # 历史性能实验目录
├── slurm_logs/                   # 作业日志
└── README.md
```

### 2.2 主要 Python 接口

| 接口 | 返回值 | 调用约定 |
|---|---|---|
| `load_pedigree(path)` | 三列 DataFrame | 当前输入必须无表头 |
| `renumber_pedigree(ped)` | 已补全、排序的 DataFrame | 先调用，再构建 A/D_A；可能修改传入数据 |
| `build_a_matrix_tabular(ped)` | `(A, ids)` | 父母必须排在子女之前 |
| `build_d_matrix_from_pedigree(ped)` | `(D_A, ids)` | 使用同样经过整理的系谱 |
| `build_g_matrix_vanraden(prefix, bending_val=0.01, block_size=2048)` | `(G, ids)` | 建议传无扩展名的 PLINK 前缀 |
| `build_d_matrix_vitezica(prefix, block_size=2048)` | `(D_G, ids)` | 常规使用 PLINK；CSV 分支行为不同 |
| `build_e_matrix_hadamard(G)` | `E` | ID 直接继承 G |
| `HMatrixBuilder(A, ids_A, G, ids_G).compute(...)` | `(H, ids_A)` | ID 统一为字符串，G 可只覆盖部分系谱个体 |
| `build_hd_matrix(D_A, ids_DA, D_G, ids_DG, ...)` | `(H_D, ids_DA)` | 复用 H 的算法和参数 |
| `save_matrix(K, ids, filename)` | 无 | 支持 `.csv` 和 `.npy` |
| `run_matrix_pipeline(...)` | 无 | 按依赖顺序构建并写入磁盘 |

H 会取 A/G 的共同 ID 计算基因型块，输出顺序保持 A 的 ID 顺序；仅在 G 中、未在 A 中出现的个体不会加入 H。调用前应核对覆盖率，避免遗漏个体。

## 3. 环境与依赖

当前是直接运行脚本的工程，尚未提供 `pyproject.toml`、安装命令入口或锁定依赖文件。

| 用途 | 依赖 |
|---|---|
| A、D_A、H、H_D、求逆与求解 | Python、NumPy、pandas、SciPy |
| PLINK G/D_G 构建 | 另需 `pysnptools` |
| Python 基准测试 | 另需 `bed-reader`，Linux `/usr/bin/time` |
| R 构建参考 | R、AGHmatrix、data.table |
| 模拟数据生成 | R、simer |
| Word 报告 | Python `python-docx` |

2026-09-07 小规模检查的环境为 Python 3.12.12、NumPy 2.3.5、SciPy 1.16.3、pandas 2.3.3。这是实测环境记录，不是最低版本要求，也不代表其他版本已测试。

在普通 Linux 工作站上，可在已有项目虚拟环境内安装核心依赖：

```bash
python -m pip install numpy pandas scipy pysnptools
```

HPC4 使用已有公共模块，无需修改公共环境。登录 HOM03 后，从自己的项目叶目录申请计算资源：

```bash
# 原作者目录；接手者改为自己的代码目录
cd /home/chensifan/HET01/HPmatrix_verified
srun --partition=het01 --cpus-per-task=1 --mem=2G --time=00:15:00 --pty bash -l

# 以下在分配的计算节点 shell 内执行
source /opt/Modules/current/init/bash
module purge
module load ifblup
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

以上资源用于小样例与自检。实际任务按个体数、SNP 数和同时驻留的矩阵数申请资源。下文计算命令均在工作站或 Slurm allocation 内运行，HOM03 登录 shell 用于编辑和提交任务。

## 4. 输入输出约定

### 4.1 系谱

当前读取器接受前三列 `ID Sire Dam`，空白或逗号分隔，**必须去掉表头**。未知父母用 `0`，ID 按字符串处理，不应把 `0` 用作真实个体 ID。

```text
1 0 0
2 0 0
3 1 2
4 1 2
```

上例中 1、2 为无亲缘基础个体，3、4 为全同胞。整理函数会补全未在 ID 列出现的父母，并按代数、字符串 ID 排序，因此输出顺序可能不同于原文件。不要按原输入行号关联下游表型，应使用输出 ID。

SIMER 生成的 `.ped` 可能带 `index sir dam` 表头；先确认格式，在副本中删除表头再使用。这里的三列系谱也不同于 PLINK 标准的含基因型文本 `.ped`，不可仅按扩展名混用。

### 4.2 基因型

常规输入为一组 PLINK 二进制文件：

```text
data/geno.bed
data/geno.bim
data/geno.fam
```

命令行传 `--bfile data/geno`。内部使用 `pysnptools.Bed(..., count_A1=False)` 读取 0/1/2 剂量，缺失读为 NaN；取 FAM 中 IID 作为输出 ID，FID 不纳入匹配键，因此 IID 需要跨家系唯一。

G/D_G 按 2048 个 SNP 一块读取（可从 Python API 修改），两者会各自读取数据和计算频率。目前没有统一的标记过滤流程；使用前应去掉全缺失位点，并确认保留了有变异的位点。

### 4.3 矩阵格式

| 文件 | 内容 |
|---|---|
| `A.csv` | 第一列为行 ID，表头为列 ID，其余为矩阵数值 |
| `A.npy` | 数值数组 |
| `A_ids.npy` | 与 `A.npy` 行列顺序一致的 ID 数组 |

**交接与后续计算优先使用 NPY，并同时保存 `_ids.npy`。** 当前 CSV 读取会丢失纯数字 ID 的前导零，并忽略列标签顺序；CSV 更适合人工查看，尚不适合作为任意 ID 的可靠往返格式。

所有下游矩阵运算都应先按 ID 对齐，再检查形状、有限值与对称性。

## 5. 快速开始与命令行用法

### 5.1 最小可运行示例：系谱 → A → 自检

在项目根目录、已加载环境的计算节点 shell 中运行：

```bash
mkdir -p handoff_demo/input handoff_demo/output
cat > handoff_demo/input/pedigree.txt <<'PED'
1 0 0
2 0 0
3 1 2
4 1 2
PED

python build_all_matrices.py build_A \
  --pedigree handoff_demo/input/pedigree.txt \
  --out handoff_demo/output/A.npy

python matrix_inverse.py
```

结果是 `handoff_demo/output/A.npy` 与 `A_ids.npy`。此例按 ID `1,2,3,4` 排序，A 应为：

```text
1.0  0.0  0.5  0.5
0.0  1.0  0.5  0.5
0.5  0.5  1.0  0.5
0.5  0.5  0.5  1.0
```

自检成功时末尾输出 `[OK] 全部通过`。该自检检查随机 SPD 矩阵的 Cholesky、CG 和 PCG，不覆盖七类矩阵的完整构建流程。

### 5.2 单独构建各类矩阵

以下假定已准备好无表头系谱 `data/pedigree.txt` 与 PLINK 前缀 `data/geno`。单矩阵命令不会自动创建输出父目录，应先创建它。

```bash
mkdir -p output

python build_all_matrices.py build_A \
  --pedigree data/pedigree.txt --out output/A.npy

python build_all_matrices.py build_DA \
  --pedigree data/pedigree.txt --out output/DA.npy

python build_all_matrices.py build_G \
  --bfile data/geno --bending 0.01 --out output/G.npy

# build_D 对应基因组显性 D_G；build_DA 对应系谱显性 D_A
python build_all_matrices.py build_D \
  --bfile data/geno --out output/DG.npy

python build_all_matrices.py build_E \
  --gmatrix output/G.npy --out output/E.npy

python build_all_matrices.py build_H \
  --amatrix output/A.npy --gmatrix output/G.npy \
  --tau 1.0 --omega 1.0 --out output/H.npy

python build_all_matrices.py build_HD \
  --damatrix output/DA.npy --dgmatrix output/DG.npy \
  --tau 1.0 --omega 1.0 --out output/HD.npy
```

H/H_D 命令展示当前接口，解释结果时需要考虑第 9 节的正则化问题。E 使用传入的 G，因此这里得到的是含 `0.01 I` 扰动的 G 的逐元素平方。

### 5.3 一次构建全部矩阵

```bash
python build_all_matrices.py run_all \
  --pedigree data/pedigree.txt \
  --bfile data/geno \
  --out_prefix output/matrix \
  --bending 0.01 --tau 1.0 --omega 1.0
```

输出后缀为 `_A.csv`、`_DA.csv`、`_G.csv`、`_DG.csv`、`_E.csv`、`_H.csv`、`_HD.csv`。**当前 `run_all` 固定输出 CSV，没有全流程 NPY 开关**；需要保留任意字符串 ID 时，使用上一节的单矩阵 NPY 命令。

也可自动识别输入：

```bash
python build_all_matrices.py run_smart \
  --input data/pedigree.txt data/geno.bed \
  --out_prefix output/matrix
```

`run_smart` 主要依赖扩展名进行识别；明确知道输入类型时，优先使用 `run_all` 或单矩阵命令。当前流程可能在缺失输入时跳过步骤并正常返回，运行后需核对预期产物。

查看参数：`python build_all_matrices.py --help` 或 `python build_all_matrices.py build_H --help`。

### 5.4 参数含义

| 参数 | 默认值 | 作用 |
|---|---|---|
| G 的 `bending_val` / CLI `--bending` | 0.01 | 构建完 G 后加 `bending × I` |
| `tau` / `--tau` | 1.0 | H/H_D 中基因组块逆的权重 |
| `omega` / `--omega` | 1.0 | H/H_D 中系谱块逆的权重 |
| H/H_D 的 `lambda_reg` | 1e-4 | 在内部求逆前对 A22/G22 加对角正则化 |
| `--use_float32` | 不启用 | H/H_D 将输入转为 float32；中间仍有 float64 运算，精度和内存需实测 |
| `block_size` | 2048 | G/D_G 每次读取的 SNP 数，仅 Python API 提供 |

H/H_D 的 CLI 当前把 `lambda_reg=1e-4` 写死，没有 `--lambda_reg` 参数。需要控制它时，应通过 Python 调用 `compute(lambda_reg=...)`；这是现有接口行为，不表示正则化问题已经修复。

`build_all_matrices.py` 顶部另有 `CONFIG`。默认 `enabled=False`；改为 True 后程序优先执行内部配置，忽略正常 CLI 分派。团队交接建议保持 False，以命令行或函数参数传入路径。

## 6. 求逆与 CG/PCG 用法

求解模块没有通用的“读入文件并求逆”CLI。直接执行 `python matrix_inverse.py` 只运行自检，业务调用应 import 函数。

### 6.1 从 A.npy 计算并保存完整逆矩阵

在第 5.1 节示例完成后，将以下内容保存为项目根目录的 `inverse_example.py`，执行 `python inverse_example.py`：

```python
import numpy as np
from matrix_inverse import safe_inv_spd, residual_metrics

base = "handoff_demo/output/A"
K = np.load(base + ".npy").astype(np.float64)
ids = np.load(base + "_ids.npy").astype(str)
assert K.shape == (len(ids), len(ids))
assert len(set(ids)) == len(ids)
assert np.isfinite(K).all()
assert np.allclose(K, K.T, rtol=1e-10, atol=1e-12)

# 此示例 A 正定，求原矩阵的逆。非零 lambda 表示求 K+lambda*I 的逆。
lam = 0.0
K_target = K + lam * np.eye(len(ids))
np.linalg.cholesky(K_target)  # 先确认本例满足 SPD 条件
K_inv = safe_inv_spd(K, lambda_reg=lam)
metrics = residual_metrics(K_target, K_inv)
print(metrics)
if metrics["frobenius"] > 1e-8:
    raise RuntimeError("本小样例的逆矩阵残差超过阈值")

np.savez_compressed(
    "handoff_demo/output/A_inv.npz",
    inv=K_inv,
    ids=ids,
    lambda_reg=lam,
    matrix_type="A",
)
```

必须针对**实际被求逆的矩阵**验证残差。`safe_inv_spd` 默认 `lambda_reg=1e-4`，并非默认求原始 K 的精确逆。上述阈值用于小样例；大规模或病态问题需结合维度与条件数设定标准。

当前 `safe_inv_spd` 在 Cholesky 失败时静默返回伪逆，不能仅凭“函数没有报错”判断求逆成功。

### 6.2 求解 Kx = b，不显式生成完整逆

```python
import numpy as np
from matrix_inverse import (
    pcg_solve, cg_solve,
    jacobi_precond_from_diag, relative_residual,
)

K = np.array([[2.0, 1.0], [1.0, 2.0]])
b = np.array([1.0, 2.0])
matvec = lambda v: K @ v
precond = jacobi_precond_from_diag(np.diag(K))

x, iterations, reported_residual = pcg_solve(
    matvec, b, precond, tol=1e-10, max_iter=100,
)
true_residual = relative_residual(K, x, b)
print("PCG:", x, iterations, reported_residual, true_residual)
if not np.isfinite(true_residual) or true_residual > 1e-8:
    raise RuntimeError("PCG 未达到本例精度要求")

x_cg, iterations_cg, reported_cg = cg_solve(
    matvec, b, tol=1e-10, max_iter=100,
)
print("CG:", x_cg, iterations_cg, relative_residual(K, x_cg, b))
```

两种方法都要求算子满足对称正定条件。PCG 此处使用 Jacobi 预条件子，即按矩阵对角元缩放。已有稀疏矩阵或无矩阵算子时，也可传入相应 `matvec`，但构建模块本身不会自动把稠密矩阵转换成无矩阵表示。

当前返回的是 `(x, 迭代次数, 相对残差)`，尚无独立的收敛状态码；零右端项和提前中断时返回残差可能不正确，应独立核对真实残差。

## 7. 集群批处理与资源

在项目根目录保存下面的 `smoke.sbatch`，先验证环境与核心自检：

```bash
#!/usr/bin/env bash
#SBATCH --job-name=hpmatrix-smoke
#SBATCH --partition=het01
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail

source /opt/Modules/current/init/bash
module purge
module load ifblup
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
python matrix_inverse.py
```

在 HOM03 提交并查看状态：

```bash
sbatch smoke.sbatch
squeue -u "$USER"
# 把 12345 替换为 sbatch 返回的实际作业编号
sacct -X -j 12345 -o JobID,State,Elapsed,ExitCode
```

输出日志位于提交目录的 `slurm-hpmatrix-smoke-<作业编号>.out/.err`。接入自己的业务命令时，每个作业内都应重新初始化 Modules，并按实际任务调整资源。

float64 单个 n×n 矩阵需要约 `8*n*n` 字节：10,000×10,000 约 0.8 GB，50,000×50,000 约 20 GB。实际峰值更高，因为同时存在输入、分解、逆、ID 对齐切片和中间矩阵。SNP 分块只能降低基因型读取的临时内存，不能消除最终 n² 存储。

数据主要在 HET01 时可选择 het01；高内存 CPU 任务按集群规则考虑 hom02。目录中的旧 `.sbatch` 使用已不存在的 `debug` 分区、个人环境及固定路径，不能直接作为当前可运行模板。

## 8. 基准测试与报告工作流

```text
SIMER 生成模拟数据
        ↓
benchmark_data/<数据集>/<N>_Simer_Data_plink/replication1/
        ├── run_benchmark.py → benchmark_summary.csv
        ├── run_inverse_benchmark.py → inverse_benchmark_summary.csv
        └── save_inverse_matrices.py → inverse_matrices/*_inv.npz
                                         
两张 summary.csv → generate_report.py / generate_report_cn.py → Word 报告
```

实验设计包含十组数据：固定 20k SNP、个体数 1k/3k/5k/8k/10k；固定 5k 个体、SNP 数 5k/10k/20k/50k/100k。模拟器当前配置为单代基础群，不能充分覆盖复杂亲缘或近交。

接手时先处理以下配置，再在 Slurm 内运行实验脚本：

- Python 实验脚本的 `HP_VERIFIED`、`DATA_BASE`、`OUT_DIR`；R 和报告脚本也有独立的固定路径。
- Rscript 路径与 R 包环境。HPC4 可通过 `env/r-breeding/4.5` 提供 AGHmatrix，模拟数据使用对应 SIMER 环境；更换机器时应重新记录版本。
- SIMER 系谱的表头、真实 ID 对齐、Python/R 正则化和缺失值处理的一致性。
- 双方统计口径、重复次数、线程数和正确性检查。

当前 benchmark 测量性能，没有执行完整逐元素准确性验证；报告里的固定加速倍数也不能随着新结果自动更新。现有结果适合留作历史实验记录，不应直接作为发布性能承诺。

`save_inverse_matrices.py` 是固定数据集的实验脚本，模块顶层会启动批量任务，**不要把它当通用库 import**。它目前只保存逆数组，没有保存 ID；通用导出应采用第 6.1 节同时保存 ID 的方式。

## 9. 验证记录与已知限制

### 9.1 验证记录

- 原 README 记录：2026-07-09 使用 6,473 个系谱个体和 3,534 个基因型个体验证。本次交接保留这项历史描述，但当前目录未包含完整的历史 stage3 验证脚本，尚不能独立复现该结论。
- 2026-09-07：在 HET01 的 Slurm 作业 5469 中进行 16 项补充检查。原求逆自检通过，Cholesky 残差 Frobenius 范数约 `1.36e-11`；PCG/CG 对参考解的相对误差约 `5.50e-13` / `6.28e-13`。
- 四个体系谱的 A 与手算一致，全同胞 D_A 为 0.25；无缺失小型基因型的 G/D_G 与直接公式一致。
- 未重跑全部大规模基准，也未把补充小样例检查扩展解释为任意数据的精度保证。

文档示例实测：第 5.1 节的四个体 A 构建与第 6 节的完整逆、CG/PCG 示例已在 HET01 allocation 中运行通过；四个体 A 的逆残差 Frobenius 范数为 `6.47e-16`，示例 CG/PCG 的真实相对残差约 `4.97e-17`。

### 9.2 待修复事项

| 优先级 | 当前行为 | 使用影响 / 后续处理 |
|---|---|---|
| 高 | 系谱按无表头读取 | SIMER 表头产生 `index/sir/dam` 三个虚假个体；历史表中 1,000 个体的 A/H 为 1,003 维。需修读取并重建受影响结果 |
| 高 | CSV 推断 ID 类型且不检查列顺序 | `001` 变为 `1`，可能错配个体；优先 NPY，后续统一可靠读写 |
| 高 | Cholesky 失败静默回退伪逆 | 不能把返回值一概视为精确逆；增加显式策略、方法状态与残差检查 |
| 高 | H/H_D 混用正则化块逆与原始 A22 | 不再保证标准分块逆关系；明确正则化模型并增加非平凡系谱测试 |
| 高 | Python/R 性能统计范围与 ID 对齐不同 | 加速比和内存比需要统一口径后重测 |
| 中 | 全缺失 SNP 进入分母、全单态 G 分母为零 | 可能改变缩放或产生 NaN；增加质量控制与明确报错 |
| 中 | D_G 的 CSV 支路固定加 `0.001 I`，普通 mean 不处理 NaN | 同数据 CSV/BED 输出不一致；合并实现并公开正则化参数 |
| 中 | CG/PCG 可能返回错误的结束残差 | 独立验证真实残差，补充收敛/中断状态 |
| 中 | 输入缺失可能跳过步骤并正常退出 | 上游流程需检查产物；后续改为可靠异常与退出码 |
| 中 | H 构建器整数 ID 可能触发 KeyError | 目前先统一为字符串；后续在入口校验类型、重复与覆盖率 |

修复建议顺序：**输入与 ID → 数值语义 → 回归测试 → 基准统计 → 工程打包与持续集成**。文档描述的是当前实现，上表的问题尚未因编写 README 而修复。

## 10. 团队仓库交接范围

建议纳入源码仓库：核心模块、README、依赖声明、少量合成测试数据、回归测试，以及去除个人路径后的实验与集群模板。依赖声明和自动化回归测试目前仍需补充。

建议排除大型模拟输入、生成矩阵、日志、环境与缓存。可在团队现有 `.gitignore` 中合并以下条目：

```gitignore
__pycache__/
*.py[cod]
.venv/
.pixi/
benchmark_data/
benchmark_results/
benchmark_results_perf/
slurm_logs/
slurm-*.out
slurm-*.err
handoff_demo/
```

不要全局忽略全部 CSV/NPY，后续的小型回归样例可能需要提交。上传前按团队仓库约定补充贡献者、算法与代码来源、许可证信息，并记录验证所用的代码版本。

交接时建议按以下顺序演示：运行第 5.1 节样例 → 查看 A 和 ID → 运行第 6 节求逆与求解 → 说明架构与 H 的 ID 对齐 → 一起确认第 9 节待修复事项。