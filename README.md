# HPmatrix：关系矩阵构建与线性系统求解

HPmatrix 将系谱与基因型关系矩阵的构建、可审计的稠密矩阵求逆、CG/PCG 线性系统求解整合为 Python 包、脚本与函数接口。本 README 用于团队交接，说明当前实现的架构、数据约定、运行方法和验证边界。

**维护者：陈思凡 · 文档更新：2026-09-08**

> 当前交接状态：可安装的研究预览版。模块拆分、七类矩阵的统一 Python API、三种输出格式、完整逆矩阵导出、G⁻¹ 的源感知 Cholesky/Woodbury 后端、输入契约和 canonical H/H_D 默认值已经落地；跨软件黄金数据、近交 D_A、稀疏逆、专用软件适配、求解器状态和正式性能基准仍待完成，详见第 9 节。

## 1. 功能与适用范围

| 矩阵/功能 | 输入 | 方法 | 输出维度 |
|---|---|---|---|
| A：系谱加性关系矩阵 | 个体、父亲、母亲三列系谱 | Tabular method，包含加性近交系数递推 | n_ped × n_ped |
| D_A：系谱显性关系矩阵 | 已补全并排序的系谱 | 基于双亲加性关系的显性近似，对角线固定为 1 | n_ped × n_ped |
| G：基因组加性关系矩阵 | PLINK BED/BIM/FAM | VanRaden Method 1，可加对角扰动 | n_geno × n_geno |
| D_G：基因组显性关系矩阵 | PLINK 或基因型 CSV | Vitezica 显性编码，可显式加对角扰动 | n_geno × n_geno |
| E：加性 × 加性上位性关系矩阵 | G | Hadamard 积，即逐元素 `G * G` | 与 G 相同 |
| H：单步加性关系矩阵 | A、G 及各自 ID | Martini 分块构建 | 与 A 相同 |
| H_D：单步显性关系矩阵 | D_A、D_G 及各自 ID | 复用 H 的分块构建器 | 与 D_A 相同 |
| G 的完整逆 | PLINK BED/BIM/FAM | 从同一中心化基因型因子自适应选择 Cholesky 或精确 Woodbury | n_geno × n_geno |
| 完整逆矩阵 | 数值矩阵 K | 严格 Cholesky；可显式选择伪逆并返回方法、秩和残差 | 与 K 相同 |
| CG / PCG | `matvec(v)`、右端项 b | 共轭梯度 / 预条件共轭梯度 | 解向量 x |

`n_ped` 包括程序补全的缺失父母。D_A 的当前定义忽略近交对显性关系的完整影响，不应作为任意近交群体下的精确显性协方差实现。

**CG/PCG 解决的是 `Kx = b`，不直接构建完整 `K⁻¹`。** 只需要预测或求解线性系统时，优先考虑求解向量；只有下游明确需要完整逆矩阵时才导出它。

当前矩阵构建和直接求逆采用 CPU NumPy/SciPy 稠密运算，没有实现 GPU 后端。PLINK 后端的 G/D_G 会分块读取 SNP，但最终仍在内存中保存完整 n×n 矩阵。专用 `build_g_inverse` 可以在 Woodbury 路径中不先物化 G，但它仍输出完整稠密 G⁻¹，因此不能消除 O(n²) 的输出空间和写盘成本。

七类原矩阵 `A`、`D_A`、`G`、`D_G`、`E`、`H`、`H_D` 及各自的完整逆均可在内存中调用，并可输出 CSV、NPY+IDs 或 NPZ。流水线负责批量构建七类原矩阵；完整逆通过对象方法、`invert_matrix` 或 CLI `invert` 按需生成，G⁻¹ 还可从 PLINK 源通过 `build_g_inverse` / CLI `build_G_inverse` 直接生成。

## 2. 代码架构

```mermaid
flowchart TD
    PED[三列系谱] --> LOAD[load_pedigree]
    LOAD --> SORT[renumber_pedigree: 补全父母与拓扑排序]
    SORT --> A[A 矩阵]
    SORT --> DA[D_A 矩阵]
    BED[PLINK BED/BIM/FAM] --> FREQ[分块读取与等位基因频率]
    FREQ --> G[G 矩阵]
    FREQ --> GINV[build_g_inverse: Cholesky / Woodbury]
    FREQ --> DG[D_G 矩阵]
    G --> E[E = G 逐元素平方]
    A --> H[HMatrixBuilder: ID 对齐与分块计算]
    G --> H
    DA --> HD[build_hd_matrix: 复用 HMatrixBuilder]
    DG --> HD
    A --> SAVE[RelationshipMatrix / save_matrix]
    DA --> SAVE
    G --> SAVE
    GINV --> SAVE
    DG --> SAVE
    E --> SAVE
    H --> SAVE
    HD --> SAVE
    SAVE --> INV[invert_matrix / CLI invert: 完整逆]
    SAVE --> SOLVE[linalg: CG / PCG]
```

代码已按职责拆分为可安装的 `hpmatrix` 包。根目录两个旧脚本保留公开 import、命令名称和参数位置，但 0.1 版有意修复了会改变科学结果的默认值与错误输入行为；H/H_D 旧默认需显式传 `lambda_reg=1e-4`。新实现不再继续堆入旧脚本，旧脚本偶然暴露的 `np`、`pd` 等依赖名不属于公开 API。

### 2.1 文件职责

```text
HPmatrix/
├── hpmatrix/
│   ├── pedigree.py               # 系谱读取、排序、A、D_A
│   ├── genomic.py                # 等位基因频率、G、D_G、E
│   ├── genomic_inverse.py        # 从 PLINK 构建精确 G 逆与 auto-v1 后端选择
│   ├── single_step.py            # H、H_D 与 ID 对齐
│   ├── api.py                    # 带 ID、类型、来源与求逆诊断的稳定入口
│   ├── linalg.py                 # 完整逆、CG/PCG、残差与自检
│   ├── io.py                     # CSV/NPY/NPZ 矩阵、ID 与元数据读写
│   ├── validation.py             # ID、形状、有限值与对称性契约
│   ├── pipeline.py               # 全矩阵流水线
│   ├── cli.py                    # 参数解析与命令分派
│   └── __main__.py               # python -m hpmatrix
├── build_all_matrices.py         # 旧构建 API/CLI 兼容入口
├── matrix_inverse.py             # 旧求解 API/自检兼容入口
├── tests/                        # characterization 与数值回归测试
├── docs/maintenance-audit.md     # 功能、算法和性能维护审计
├── pyproject.toml                # 包元数据、依赖与 hpmatrix 命令
└── README.md
```

### 2.2 推荐的 Python 接口

包级 `build_*` 函数统一返回 `RelationshipMatrix`。对象包含 `.matrix`、`.ids`、`.kind`、`.metadata`；`.save()` 保留 ID 顺序，`.inverse()` 返回同样可保存的带标签对象，并在 `.diagnostics` 中记录方法、秩、λ 与残差。G 还有从 PLINK 源直接构建完整逆的 `build_g_inverse`，使实现能够访问 Woodbury 所需的中心化基因型因子。

```python
from hpmatrix import build_a, build_e, build_g, build_g_inverse, build_h

A = build_a("data/pedigree.txt", output_path="output/A.npz")
G = build_g("data/geno", bending_val=0.01, output_path="output/G.npz")
G_inv = build_g_inverse(
    "data/geno",
    bending_val=0.01,
    inverse_method="auto",
    output_path="output/G_inverse.npz",
)
E = build_e(G, output_path="output/E.npz")
H = build_h(A, G, tau=1.0, omega=1.0, output_path="output/H.npz")
A_inv = A.inverse(output_path="output/A_inverse.npz")

print(H.kind, H.shape, H.ids[:3])
print(A_inv.diagnostics.method, A_inv.diagnostics.residual_frobenius)
print(G_inv.diagnostics.method, G_inv.metadata["auto_policy"])
```

| 接口 | 结果类型 | 作用 |
|---|---|---|
| `build_a(pedigree)` | `RelationshipMatrix(kind="A")` | 从路径或 DataFrame 构建 A |
| `build_da(pedigree)` | `RelationshipMatrix(kind="D_A")` | 构建当前非近交定义的 D_A |
| `build_g(prefix, bending_val=0.01, block_size=2048)` | `RelationshipMatrix(kind="G")` | 从 PLINK 前缀构建 G |
| `build_g_inverse(prefix, bending_val=0.01, block_size=2048, *, inverse_method="auto", lambda_reg=0)` | `RelationshipMatrix(kind="G_inverse")` | 从 PLINK 前缀直接构建精确稠密 G⁻¹；可选 Cholesky/Woodbury |
| `build_dg(source, block_size=2048, bending_val=0)` | `RelationshipMatrix(kind="D_G")` | 从 PLINK 前缀或 CSV 构建 D_G；两种后端默认都不加 ridge |
| `build_e(G)` | `RelationshipMatrix(kind="E")` | 接受带标签对象、`(matrix, ids)` 或显式带 IDs 的数组 |
| `build_h(A, G, ...)` | `RelationshipMatrix(kind="H")` | 校验输入类型与 ID 后构建 H |
| `build_hd(D_A, D_G, ...)` | `RelationshipMatrix(kind="H_D")` | 校验输入类型与 ID 后构建 H_D |
| `invert_matrix(K, ...)` / `artifact.inverse()` | `RelationshipMatrix(kind="*_inverse")` | 对任一类矩阵构建可审计的完整逆 |
| `load_relationship_matrix(path, kind=None)` | `RelationshipMatrix` | 读取 CSV、NPY 或 NPZ；NPZ 会恢复类型、来源和逆诊断 |

`pedigree.py`、`genomic.py`、`genomic_inverse.py`、`single_step.py` 和 `linalg.py` 中返回裸数组、`(matrix, ids)` 或结构化数值结果的低层函数继续保留，供旧代码和算法级调用使用。`save_matrix`、`run_matrix_pipeline`、`validate_relationship_matrix` 与 `invert_spd` 也仍是公开兼容入口。

H 要求 G 的所有 ID 都存在于 A 中，允许 G 只覆盖部分系谱个体；计算时按 A 的顺序重排 G，输出顺序保持 A 的 ID 顺序。

## 3. 环境与依赖

项目现已提供 `pyproject.toml`。核心安装不强制引入 PLINK 读取器；构建 G/D_G 时再安装 `plink` extra。

| 用途 | 依赖 |
|---|---|
| 仅 `matrix_inverse.py` / `hpmatrix.linalg` 求逆与求解 | Python、NumPy、SciPy |
| A、D_A、H、H_D、CSV/NPY/NPZ I/O 与统一 CLI | 另需 pandas（完整核心包会安装） |
| PLINK G/D_G 构建 | 另需 `pysnptools` |
| 测试 | 另需 `pytest` |
| 后续跨软件参考 | R、AGHmatrix；或 HPC4 的 HIBLUP/BLUPF90 Module |

在普通工作站上建议使用项目隔离环境：

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q

# 需要从 PLINK BED/BIM/FAM 构建 G 或 D_G 时：
python -m pip install -e ".[plink,test]"
```

`pyproject.toml` 中的版本是当前兼容下限声明；GitHub CI 覆盖 Linux 上的 Python 3.10、3.12 和 3.13，并从构建后的 wheel 外部检查新旧入口。本轮在本地 Python 3.12 环境通过 427 项测试；其中包括 57 项 G 逆专项测试和 3 项 CLI 增量测试。真实 PLINK fixture 和 Windows/macOS CI 仍未进入支持矩阵。

HPC4 只用于本地黄金测试通过后的规模、病态矩阵和跨软件验证。所有连接、提交和控制只经 HOM03；分区、资源和 Module 在每次提交前动态发现，重任务不得在登录 shell 运行。详见 `docs/maintenance-audit.md` 第 8 节。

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

G 与 PLINK 后端的 D_G 按 2048 个 SNP 一块读取（可从 Python API 修改），两者会各自读取数据和计算频率；D_G 的 CSV 后端当前整表读取。输入剂量必须为 `0/1/2/NaN`；全缺失位点会从分子和缩放分母同时排除，全数据无多态信息时明确报错。MAF、call rate、HWE、外部频率和标记权重仍应在上游完成。

### 4.3 矩阵格式

| 文件 | 内容 |
|---|---|
| `A.csv` | 第一列为行 ID，表头为列 ID，其余为矩阵数值 |
| `A.npy` + `A_ids.npy` | 数值数组与同名 ID sidecar，适合高效数值交换 |
| `A.npz` | 单文件保存 `matrix`、`ids` 与版本化 JSON 元数据 |

**可复现交接和逆矩阵归档优先使用 NPZ。** 它会保存矩阵类型、构建参数、复合矩阵的上游来源以及逆矩阵诊断。NPY 更适合只需要数值与 ID 的快速交换；CSV 适合小矩阵检查和通用文本互操作。三种格式读取时都会检查矩阵与 ID，CSV 还要求行列标签完全相同且顺序一致。CSV/NPY 不嵌入构建元数据：`RelationshipMatrix.save()` 只输出数值与 ID；若直接向低层 `save_matrix(..., metadata=...)` 请求这两种格式，则会明确报错，避免误以为 metadata 已被保存。

所有下游矩阵运算都应先按 ID 对齐，再检查形状、有限值与对称性。

## 5. 快速开始与命令行用法

下列示例使用安装后提供的 `hpmatrix` 命令；`python -m hpmatrix` 等价。根目录 `python build_all_matrices.py` 仍作为旧命令兼容入口。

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

hpmatrix build_A \
  --pedigree handoff_demo/input/pedigree.txt \
  --out handoff_demo/output/A.npz

hpmatrix invert \
  --matrix handoff_demo/output/A.npz \
  --out handoff_demo/output/A_inverse.npz
```

结果是两个各自包含矩阵、ID 与元数据的 NPZ 文件。此例按 ID `1,2,3,4` 排序，A 应为：

```text
1.0  0.0  0.5  0.5
0.0  1.0  0.5  0.5
0.5  0.5  1.0  0.5
0.5  0.5  0.5  1.0
```

逆文件会记录 Cholesky/伪逆方法、λ、秩和残差。另可运行 `python matrix_inverse.py` 执行随机 SPD 矩阵的 Cholesky、CG 和 PCG 自检；它不替代七类矩阵的完整测试套件。

### 5.2 单独构建各类矩阵

以下假定已准备好无表头系谱 `data/pedigree.txt` 与 PLINK 前缀 `data/geno`。单矩阵命令不会自动创建输出父目录，应先创建它。

```bash
mkdir -p output

hpmatrix build_A \
  --pedigree data/pedigree.txt --out output/A.npz

hpmatrix build_DA \
  --pedigree data/pedigree.txt --out output/DA.npz

hpmatrix build_G \
  --bfile data/geno --bending 0.01 --out output/G.npz

# 从基因型源直接构建精确稠密 G 逆；auto 会记录实际后端和选择原因
hpmatrix build_G_inverse \
  --bfile data/geno --bending 0.01 --lambda-reg 0 \
  --method auto --block-size 2048 --out output/G_inverse.npz

# build_DG 是规范名称；旧命令 build_D 仍保留一个兼容周期
hpmatrix build_DG \
  --bfile data/geno --bending 0 --out output/DG.npz

hpmatrix build_E \
  --gmatrix output/G.npz --out output/E.npz

hpmatrix build_H \
  --amatrix output/A.npz --gmatrix output/G.npz \
  --tau 1.0 --omega 1.0 --lambda_reg 0 \
  --out output/H.npz

hpmatrix build_HD \
  --damatrix output/DA.npz --dgmatrix output/DG.npz \
  --tau 1.0 --omega 1.0 --lambda_reg 0 \
  --out output/HD.npz
```

H/H_D 默认不再隐式正则化 A22/G22，符合当前选定的 Martini 分块公式。E 使用传入的 G，因此这里得到的是含 `0.01 I` 扰动的 G 的逐元素平方。

### 5.3 一次构建全部矩阵

```bash
hpmatrix run_all \
  --pedigree data/pedigree.txt \
  --bfile data/geno \
  --out_prefix output/matrix \
  --output-format npz --bending 0.01 --dg-bending 0 \
  --tau 1.0 --omega 1.0
```

输出为 `_A.npz`、`_DA.npz`、`_G.npz`、`_DG.npz`、`_E.npz`、`_H.npz`、`_HD.npz`。`--output-format` 可统一选择 `csv`、`npy` 或 `npz`，默认仍为 `csv`；正式归档建议显式选择 `npz`。

也可自动识别输入：

```bash
hpmatrix run_smart \
  --input data/pedigree.txt data/geno.bed \
  --out_prefix output/matrix --output-format npz
```

`run_smart` 主要依赖扩展名进行识别；明确知道输入类型时，优先使用 `run_all` 或单矩阵命令。流水线会在创建目录或写文件前检查输入：无输入、缺失系谱、不完整的 PLINK `.bed/.bim/.fam` 三件套，以及无法产生任何结果的配置都会明确失败。合法的 pedigree-only、PLINK-only 和 CSV-only D_G 部分流水线仍受支持。

查看参数：`hpmatrix --help` 或 `hpmatrix build_H --help`。

### 5.4 参数含义

| 参数 | 默认值 | 作用 |
|---|---|---|
| G 的 `bending_val` / CLI `--bending` | 0.01 | 构建完 G 后加 `bending × I` |
| G⁻¹ 的 `inverse_method` / CLI `build_G_inverse --method` | `auto` | 可选 `auto`、`cholesky`、`woodbury`；auto-v1 的确定性边界见第 6.2 节 |
| G⁻¹ 的 `lambda_reg` / CLI `build_G_inverse --lambda-reg` | 0 | 求逆目标额外加入的 ridge；总 ridge 为 `bending_val + lambda_reg` |
| CLI `build_G_inverse --block-size` | 2048 | 计算频率和中心化因子时每次读取的 SNP 数 |
| D_G 的 `bending_val` / CLI `--bending`、流水线 `--dg-bending` | 0 | 构建完 D_G 后显式加 `bending × I`；CSV 与 BED 语义一致 |
| `tau` / `--tau` | 1.0 | H/H_D 中基因组块逆的权重 |
| `omega` / `--omega` | 1.0 | H/H_D 中系谱块逆的权重 |
| H/H_D 的 `lambda_reg` / `--lambda_reg` | 0 | canonical 公式；正值显式启用旧版 A22/G22 双块 ridge 兼容行为 |
| `--use_float32` | 不启用 | H/H_D 使用局部 float32 工作矩阵；不污染 builder，部分逆/中间量仍为 float64，收益需实测 |
| `block_size` | 2048 | G/D_G 每次读取的 SNP 数；普通构建器由 Python API 提供，`build_G_inverse` 另有 CLI `--block-size` |
| 流水线 `--output-format` | `csv` | 一次选择七类矩阵的 `csv`、`npy` 或 `npz` 输出 |

旧版 H/H_D 默认结果需要复现时，明确传 `--lambda_reg 1e-4`。旧 CSV D_G 的固定 ridge 结果可用 `bending_val=0.001` 或 `--bending 0.001` 重现；当前 CSV/BED 默认均为 0。上述兼容值都不应被解释为 canonical 默认值。

旧模块 `build_all_matrices.py` 继续导出共享的 `CONFIG`。默认 `enabled=False`；调用前把 `CONFIG["enabled"]` 改为 True 后，程序优先执行内部配置并忽略正常 CLI 分派。新代码也可从 `hpmatrix.CONFIG` 访问同一个字典；团队交接建议保持 False，以命令行或函数参数传入路径。

## 6. 求逆与 CG/PCG 用法

完整逆既可通过带标签 Python API，也可通过 `hpmatrix invert` 从 CSV、NPY 或 NPZ 输入直接生成。G⁻¹ 的专用入口还可以直接读取 PLINK 并使用 Woodbury。直接执行 `python matrix_inverse.py` 仍只运行旧自检。

### 6.1 计算并保存完整逆矩阵

Python API 会保留矩阵类型、ID、上游来源和数值诊断：

```python
from hpmatrix import load_relationship_matrix

A = load_relationship_matrix("handoff_demo/output/A.npz")
A_inv = A.inverse(output_path="handoff_demo/output/A_inverse.npz")
diag = A_inv.diagnostics
print(diag.method, diag.rank, diag.residual_frobenius)
if diag.residual_frobenius > 1e-8:
    raise RuntimeError("本小样例的逆矩阵残差超过阈值")
```

等价 CLI 为：

```bash
hpmatrix invert \
  --matrix handoff_demo/output/A.npz \
  --out handoff_demo/output/A_inverse.npz \
  --lambda_reg 0 --fallback raise
```

输入为 CSV/NPY 时没有可推断的矩阵类型，可额外传 `--matrix-name A`。严格接口会检查非空方阵、有限实数和对称性，默认 `lambda_reg=0`、`fallback="raise"`；确实需要 Moore–Penrose 伪逆时须显式传 `fallback="pinv"`。结果中的残差针对**实际被求逆的矩阵**（含显式 ridge）计算。上述阈值用于小样例；大规模或病态问题需结合维度与条件数设定标准。

低层 `invert_spd` 返回 `InverseResult`，适合只处理裸数组的调用。`safe_inv_spd` 仅作为旧 API 兼容入口：它仍默认 `lambda_reg=1e-4`、返回裸数组并在 Cholesky 失败时回退伪逆；新代码不要用它推断求逆方法。

### 6.2 从 PLINK 基因型直接构建 G⁻¹

`build_g_inverse` 返回可保存的 `RelationshipMatrix(kind="G_inverse")`。它和通用 `.inverse()` 的区别是：前者在调用时仍可从 PLINK 取得构建 G 所需的中心化基因型因子，因此可以选择 Woodbury；一个已经保存的 G 矩阵不包含这个因子，`G.inverse()`、`invert_matrix(G)` 和 CLI `invert` 只能走通用稠密求逆路径。

```python
from hpmatrix import build_g_inverse

G_inv = build_g_inverse(
    "data/geno",
    bending_val=0.01,
    lambda_reg=0.0,
    block_size=2048,
    inverse_method="auto",
    output_path="output/G_inverse.npz",
)

print(G_inv.kind, G_inv.diagnostics.method)
print(G_inv.metadata["selection_reason"])
print(G_inv.metadata["total_ridge"])
```

CLI 对应为：

```bash
hpmatrix build_G_inverse \
  --bfile data/geno \
  --bending 0.01 --lambda-reg 0 \
  --method auto --block-size 2048 \
  --out output/G_inverse.npz
```

设 `Z` 是 n×q 的均值填补并中心化后的非零基因型列，`s = sum(2*p_j*(1-p_j))`，总 ridge 为

$$
\delta=\mathtt{bending\_val}+\mathtt{lambda\_reg}.
$$

求逆目标和 Woodbury 形式分别为

$$
G_\delta=\frac{ZZ^\mathsf T}{s}+\delta I_n,
\qquad
G_\delta^{-1}=\frac{1}{\delta}\,\left[I_n-Z\left(Z^\mathsf TZ+s\delta I_q\right)^{-1}Z^\mathsf T\right].
$$

这里的 q 是经过输入校验、缺失值均值填补和中心化后**确实非零的标记列数**，不是 BIM 中的原始 SNP 数，也不是仅有至少一个观测值的列数。零中心化列不进入 Woodbury 对偶矩阵；VanRaden 缩放 s 仍按 G 的公开构建契约计算。

`inverse_method="auto"` 使用固定且可复现的 `auto-v1` 规则：

- 专用入口首先要求 `delta > 0`；样本中心化使未加 ridge 的 G 含常数向量零空间，因此 `delta == 0` 时无精确完整逆，`auto`、`cholesky` 和 `woodbury` 都直接报错；
- 在 `delta > 0` 的前提下，仅当 `2*q < n` 时选择 Woodbury；
- `2*q == n` 以及 `2*q > n` 均选择 Cholesky；
- 显式 `cholesky` 或 `woodbury` 服从用户选择，但仍须满足正总 ridge 契约，不会静默换后端。

NPZ 会记录请求方法、实际方法、`auto_policy="positive-total-ridge-and-2q-lt-n-v1"`、选择原因、`individual_count`、`effective_marker_count`、缩放值与总 ridge。两种后端构造的是同一个精确稠密目标；Cholesky 的主要工作量为 O(n³)，Woodbury 为 O(n²q+nq²+q³)。这是算法复杂度边界，不是跨机器速度保证；实际时间还受 BLAS/LAPACK、线程、内存带宽和数据布局影响。

Woodbury 避免分解 n×n 的 G，但不能绕过完整逆的输出下界：结果本身有 n² 个 `float64`，至少占 `8*n*n` 字节，时间仍含 O(n²q)，CSV/NPY/NPZ 写盘也是 O(n²)。若下游只需要 `G^-1 @ b`，应向 `cg_solve`/`pcg_solve` 提供合适的 `matvec`，或使用后续的基因型算子接口，而不是生成每一列完整逆。

### 6.3 求解 Kx = b，不显式生成完整逆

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

当前返回的是 `(x, 迭代次数, 相对残差)`；零右端项会直接返回 0，其他退出路径会额外调用一次 `matvec(x)` 重算真实残差。接口仍没有独立的收敛/breakdown 状态码，生产流程需同时检查迭代次数、残差和有限性。

## 7. 集群批处理与资源

普通自检和小矩阵公式回归应先在本地完成。只有本地门槛通过后，才把明确的源码清单同步到 HPC4，以不可变 run ID 通过 HOM03 提交单节点 `sbatch` 作业。每次运行都要保存源码与数据哈希、运行时、精确命令、Slurm 状态、进程退出、科学验证结果和资源证据；重试使用新的 run ID，不覆盖旧证据。

分区、节点状态、账户/QoS、内存和时限必须在提交前动态发现。计算优先与数据来源共置；HET01 来源数据通常候选 `het01`，HOM02 来源数据通常候选 `hom02`，但候选名不能替代实时检查。每个作业内重新初始化 Modules，并记录实际解析到的 Python 与依赖。登录节点只用于检查、同步、提交和监控。

float64 单个 n×n 矩阵需要约 `8*n*n` 字节：10,000×10,000 约 0.8 GB，50,000×50,000 约 20 GB。实际峰值更高，因为同时存在输入、分解、逆、ID 对齐切片和中间矩阵。SNP 分块只能降低基因型读取的临时内存，不能消除最终 n² 存储。

数据主要在 HET01 时可选择 het01；高内存 CPU 任务按集群规则考虑 hom02。目录中的旧 `.sbatch` 使用已不存在的 `debug` 分区、个人环境及固定路径，不能直接作为当前可运行模板。

## 8. 历史基准测试与报告工作流（当前快照未包含）

当前 Git 快照不包含下图提到的 `run_benchmark.py`、R 数据生成器、报告脚本、数据或历史 Slurm 脚本，因此这条工作流现在不能从本仓库复现。下图只保留为旧实验设计线索，不能视为可运行交付物。

```text
SIMER 生成模拟数据
        ↓
benchmark_data/<数据集>/<N>_Simer_Data_plink/replication1/
        ├── run_benchmark.py → benchmark_summary.csv
        ├── run_inverse_benchmark.py → inverse_benchmark_summary.csv
        └── save_inverse_matrices.py → inverse_matrices/*_inv.npz
                                         
两张 summary.csv → generate_report.py / generate_report_cn.py → Word 报告
```

旧实验设计包含十组数据：固定 20k SNP、个体数 1k/3k/5k/8k/10k；固定 5k 个体、SNP 数 5k/10k/20k/50k/100k。其模拟器据文档为单代基础群，不能覆盖复杂亲缘或近交。重建基准前必须先统一 Python/R 的样本、ID、marker QC、频率、正则化、线程数、计时边界和逐元素正确性门槛；历史加速倍数不作为发布承诺。

## 9. 验证记录与已知限制

### 9.1 验证记录

- 原 README 记录：2026-07-09 使用 6,473 个系谱个体和 3,534 个基因型个体验证。本次交接保留这项历史描述，但当前目录未包含完整的历史 stage3 验证脚本，尚不能独立复现该结论。
- 2026-09-07：在 HET01 的 Slurm 作业 5469 中进行 16 项补充检查。原求逆自检通过，Cholesky 残差 Frobenius 范数约 `1.36e-11`；PCG/CG 对参考解的相对误差约 `5.50e-13` / `6.28e-13`。
- 四个体系谱的 A 与手算一致，全同胞 D_A 为 0.25；无缺失小型基因型的 G/D_G 与直接公式一致。
- 未重跑全部大规模基准，也未把补充小样例检查扩展解释为任意数据的精度保证。
- 2026-09-08：完成首轮模块拆分、带标签 API/输出契约和源感知 G⁻¹。本地 427 项测试覆盖新旧导出与签名、A/D_A/G/D_G/E/H/H_D、七类完整逆、57 项 G 逆专项、3 项 CLI 增量、CSV/NPY/NPZ 往返、流水线、输入错误和求解自检。

历史数值样例曾在 HET01 allocation 中运行通过：四个体 A 的逆残差 Frobenius 范数为 `6.47e-16`，示例 CG/PCG 的真实相对残差约 `4.97e-17`。当前第 5.1/6.1 节的 NPZ 与带标签 API 工作流由本地自动化测试覆盖，尚未借此声称新的集群规模结论。

### 9.2 当前限制与本轮已解决项

| 状态 | 行为 | 使用影响 / 后续处理 |
|---|---|---|
| 已解决 | 已知 `index/sir/dam` 等系谱表头 | 现在明确拒绝；重复 ID、自亲、任意亲子环和未前置父母也会在构矩阵前报错 |
| 已解决 | CSV/NPY/NPZ 矩阵与 ID 契约 | 保留文本 ID，检查 ID 唯一性、行列顺序、形状、有限值和对称性；NPZ 另保存版本化元数据 |
| 已解决 | 七类矩阵和完整逆缺少统一应用接口 | `RelationshipMatrix`、七个 `build_*`、`invert_matrix`、CLI `invert` 及三格式流水线已覆盖 |
| 已解决 | 严格完整逆 | `invert_spd` 默认失败即报错；显式伪逆会返回方法、秩、λ 和真实目标残差 |
| 已解决 | G⁻¹ 不能利用中心化基因型因子 | `build_g_inverse` / `build_G_inverse` 提供精确 Cholesky/Woodbury 后端，并记录 auto-v1 决策与真实残差 |
| 已解决 | H/H_D 隐式 `1e-4` 双块 ridge | canonical 默认改为 0；旧结果通过显式 `--lambda_reg 1e-4` 可复现 |
| 已解决 | 全缺失/非法/无信息 SNP | 全缺失位点不进入分母，非法剂量和零信息集合明确报错 |
| 待处理 | Python/R 性能统计范围与 ID 对齐不同 | 加速比和内存比需要统一口径后重测 |
| 已解决 | D_G 的 CSV/BED ridge 语义不同 | 两个后端统一为显式 `bending_val`，默认 0；旧 CSV 结果可显式传 0.001 复现 |
| 待处理 | D_A 仅是非近交定义 | 近交群体需方法限定、警告和另行验证的完整定义 |
| 部分解决 | CG/PCG 终止契约不完整 | 真实退出残差已重算；仍需增加结构化收敛/breakdown 状态和输入域校验 |
| 已解决 | pipeline 输入缺失或配置无法产生产物 | 无输入抛 `ValueError`；缺失系谱/PLINK 三件套抛 `FileNotFoundError`；CSV 仅在 `build_de=True` 时作为 D_G 输入 |
| 待处理 | 无稀疏 A 逆、H 逆校正块及目标软件格式 | 这是下一批性能与 BLUPF90/HIBLUP/ASReml 兼容工作的重点 |

后续顺序：**数值变换分层与外部频率 → 稀疏逆与软件适配 → CG/PCG 状态 → 同口径性能基准 → 稳定版发布**。BLAS 负责的矩阵乘法和 LAPACK 分解继续复用 NumPy/SciPy；优化重点是算法路径、内存副本、稀疏表示和 I/O。

## 10. 团队仓库交接范围

当前已纳入核心模块、README、依赖声明、小型回归测试、Linux 多版本 CI 和 wheel 外部烟测。CSV/NPY/NPZ 是通用数值交换格式，并不等于 BLUPF90、HIBLUP 或 ASReml 的专用适配器。下一步应补充稳定的合成 PLINK fixture、目标软件端到端测试、Windows/macOS CI、贡献指南、算法来源和许可证；许可证须由维护者选择，当前仍阻断正式开源发布。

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

不要全局忽略全部 CSV/NPY/NPZ，后续的小型回归样例可能需要提交。正式发布前按团队仓库约定补充贡献者、算法与代码来源、许可证信息，并记录验证所用的代码版本。

交接时建议按以下顺序演示：用 `RelationshipMatrix` 构建 A/G/H → 重载 NPZ 并检查来源 → 用 `.inverse()` 或 CLI `invert` 导出通用逆 → 用 `build_g_inverse` 演示 auto-v1 的 G⁻¹ 后端与元数据 → 演示 pipeline 三种格式 → 一起确认第 9 节剩余限制。
