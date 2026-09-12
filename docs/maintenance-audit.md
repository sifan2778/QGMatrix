# Quantitative Genetics Matrix Toolkit 功能、算法与性能维护审计

> 审计日期：2026-09-12
> 审计对象：`README.md`、拆分前 Git 基线中的两个源码文件，以及拆分后的 `qgmatrix/` 包、公开 API、CLI、I/O、流水线与兼容入口
> 当前决策：机械拆分、稠密矩阵公开 API/输出契约、A⁻¹/D_A⁻¹/G⁻¹/D_G⁻¹/H⁻¹/H_D⁻¹ 的专用稠密路径和首轮 P0 修复已完成；项目可作为研究预览版使用，尚未达到正式开源稳定版门槛

## 1. 文档目的与证据等级

本文用于给后续维护者划定边界：哪些功能已经存在，哪些公式仅在特定假设下成立，哪些行为虽然有风险但必须在本轮机械拆分中保持不变，以及何时才需要使用 HPC4、IF-REML、HIBLUP 或 BLUPF90 做科学与性能验证。

文中结论按以下等级标记：

- **已验证事实**：可由当前源码、README、仓库内接口或本次本地小型数值复现直接确认。
- **实现推断**：依据代码路径、线性代数性质或复杂度分析得到，尚未由正式基准或跨软件试验完整验证。
- **待验证**：需要新增自动化测试、外部参考实现或集群试验才能确认。

README 中记录的 2026-07-09 stage3 和 2026-09-07 HET01 作业结果属于“历史记录”。由于当前目录没有包含完整的 stage3 验证闭包，本文不把这些历史描述提升为可独立复现的事实。

### 1.1 本轮维护进展（2026-09-08）

本文第 3 节保留“机械拆分时冻结行为”的历史边界；其后已按独立测试批次完成以下有意迁移：

- H/H_D、CLI、pipeline 与 `CONFIG` 的 canonical 默认统一为 `lambda_reg=0`；显式 `1e-4` 精确保留旧双块 ridge 结果。
- 全缺失 SNP 从 G/D_G 的分子与分母同时排除；`0/1/2/NaN` 输入域、零信息标记集和块大小已有明确校验。
- 新增 `invert_spd` 严格接口；伪逆必须显式选择，并返回方法、λ、秩和针对真实目标的残差。包级 exact inverse 默认再以 `max_residual=1e-8` 拒绝残差不合格的病态结果；旧 `safe_inv_spd` 仅保留兼容语义。
- CSV/NPY/NPZ 行列 ID、形状、数值、有限性和对称性统一校验；整数/字符串 ID 对齐、重复 ID、G 非 A 子集均明确处理。
- 系谱改用迭代拓扑代次计算，拒绝真实个体 ID=0、重复、自亲和环；D_A 的现有非近交公式保持不变，但临时矩阵改为有限行块。
- H 的 float32 选择改为单次调用的局部状态，密集临时量在最后使用后释放；pipeline 不再保留 E/H/H_D，并在最后消费者完成后释放源矩阵。
- 新增带标签 `RelationshipMatrix` 及七个包级构建器；每种 A、D_A、G、D_G、E、H、H_D 都能由 Python API 输出并生成带同一 ID 顺序的完整逆。
- 新增 `build_a_inverse` 与 CLI `build_A_inverse`；按 Henderson 的 `(I-P)'D^-1(I-P)` 直接构造与当前 tabular A 一致的完整稠密 A⁻¹，总体为 O(n²)，不再对 A 做通用 O(n³) 分解。
- 新增 `build_da_inverse` 与 CLI `build_DA_inverse`；对当前非近交、对角固定为 1 的 D_A，在 `2k<n` 时使用精确全同胞类压缩，在 `2k>=n` 时使用完整 Cholesky，k 为无序完整双亲类数。
- 新增源感知 `build_g_inverse` 与 CLI `build_G_inverse`；可从 PLINK 中心化基因型因子构建精确稠密 G⁻¹，并以固定 `auto-v1` 边界在 Cholesky 与 Woodbury 之间选择。
- 新增 `build_dg_inverse` 与 CLI `build_DG_inverse`；CSV/PLINK 共用 Vitezica 因子路径，auto 在正总 ridge 且 `2q<n` 时使用精确 Woodbury，零总 ridge 使用严格 Cholesky。
- 新增 `build_h_inverse` / `build_hd_inverse` 及对应 CLI；直接组装 canonical block precision，不先构造 H/H_D，不提供 legacy lambda，并拒绝把带诊断的 component pinv 当作 exact 分量逆。
- 新增自包含 NPZ schema，保存格式版本、矩阵类型、构建参数、复合矩阵来源和逆诊断；矩阵指纹 v2 绑定 ID 顺序、精确 dtype 与规范化字节序后的数值字节，产物指纹再绑定 kind 和完整 metadata；CSV/NPY 保留为纯数值交换格式。
- CLI 新增规范名称 `build_DG` 和通用 `invert`，pipeline 可统一输出 CSV/NPY/NPZ；旧 `build_D` 继续兼容。
- D_G 的 CSV/BED 后端统一为显式 `bending_val`，默认均为 0；旧 CSV 的 `0.001 I` 可显式复现。
- 所有公开逆仍返回并可保存完整 n×n 稠密矩阵，返回空间和输出至少为 O(n²)。GEMM、Cholesky、三角求解和 SVD 继续复用 NumPy/SciPy 所链接的 BLAS/LAPACK，没有重写底层数值内核。
- 产品品牌统一为 Quantitative Genetics Matrix Toolkit；分发名使用 `quantitative-genetics-matrix-toolkit`，只有 Python 包和 CLI 使用代码名 `qgmatrix`。0.2.0 同步迁移 NPZ 格式标识和指纹域，不保留 0.1.x 命名空间或归档协议别名。

这些修复已有针对专用逆边界、数值等价、API/CLI、I/O 与失败语义的本地测试；最终通过数以最终 CI 为准，不在合并前审计中预填。它们尚不能替代跨软件黄金数据与大规模基准。

## 2. 当前功能覆盖

| 能力 | 当前实现 | 当前数学语义 | 审计状态 |
|---|---|---|---|
| 系谱加性矩阵 A | `build_a_matrix_tabular` | 二倍体 numerator relationship matrix；未知亲本视为无关基础个体 | 核心递推已通过小型手算复现 |
| 系谱显性矩阵 D_A | `build_d_matrix_from_pedigree` | 非近交 Cockerham/Henderson 型双亲关系公式，对角固定为 1 | 与当前 AGHmatrix 实现形式一致；近交推广未实现 |
| 基因组加性矩阵 G | `build_g_matrix_vanraden` | VanRaden Method 1，样本等位基因频率，缺失剂量均值填充，默认再加 `0.01 I` | 核心公式、全缺失排除和输入域已有测试；变换语义仍需分层 |
| 基因组显性矩阵 D_G | `build_d_matrix_vitezica` | Vitezica 正交显性编码；BED/CSV 共用显式 bending，默认 0 | 核心公式、缺失频率和后端一致性已有测试 |
| 加性×加性上位性矩阵 E | `build_e_matrix_hadamard` | 输入 G 的 Hadamard 平方 `G ∘ G` | 实现与其声明一致；输入 G 是否已正则化未区分 |
| 单步加性矩阵 H | `HMatrixBuilder.compute` | Martini 的 `tau`/`omega` 分块构造；canonical 默认不加内部 ridge | 默认与直接 H 逆公式核对通过；正值仅作旧版兼容 |
| 单步显性矩阵 H_D | `build_hd_matrix` | 将 D_A/D_G 送入同一个 Martini 分块构造器 | 继承 D_A、D_G、H 的全部假设和风险 |
| 带标签稠密矩阵 API | `RelationshipMatrix`、七个 `build_*`、`load_relationship_matrix` | 将数值、ID、类型、来源和逆诊断作为一个产物传递 | 七类矩阵及其完整逆覆盖 CSV/NPY/NPZ 往返测试 |
| 稠密完整逆 | `RelationshipMatrix.inverse`、`invert_matrix`、CLI `invert`、低层 `invert_spd` | 新接口严格 Cholesky/显式伪逆；旧 `safe_inv_spd` 仍默认 `(K+1e-4 I)^{-1}` 并回退 | 新接口返回方法、λ、秩和残差；旧接口不用于新代码 |
| 系谱直接 A⁻¹ | `build_a_inverse`、`build_a_inverse_from_pedigree`、CLI `build_A_inverse` | Henderson `A^-1=(I-P)'D^-1(I-P)`；含当前 tabular A 的亲本近交系数 | 精确完整稠密输出；总体 O(n²)，无隐式 ridge/pinv |
| 当前 D_A 的专用逆 | `build_da_inverse`、`build_da_inverse_from_pedigree`、CLI `build_DA_inverse` | 全同胞类均值/对比精确分解或完整 Cholesky；auto 边界 `2k<n` | 只针对当前非近交、对角 1 目标；显式 pinv 回退不享受压缩保证 |
| PLINK 源感知 G⁻¹ | `build_g_inverse`、`build_g_inverse_vanraden`、CLI `build_G_inverse` | 同一 VanRaden 目标的精确 Cholesky 或 Woodbury 完整逆；auto-v1 使用总 ridge 与 n/q 决策 | 输出 `G_inverse` 并保存源统计、选择策略、方法、秩和真实残差 |
| CSV/PLINK 源感知 D_G⁻¹ | `build_dg_inverse`、`build_dg_inverse_vitezica`、CLI `build_DG_inverse` | 同一 Vitezica 目标的精确 Cholesky/Woodbury 完整逆；正 ridge 的 auto 边界为 `2q<n` | 零 ridge 保留严格 Cholesky；秩不足时不静默 pinv |
| canonical H⁻¹/H_D⁻¹ | `build_h_inverse`、`build_hd_inverse`、`build_single_step_inverse` 及对应 CLI | `K_base^-1 + embed(tau*K_genomic^-1 - omega*K_base22^-1)` | 不构造 H/H_D；只接受 exact 分量，不提供 legacy lambda；诊断范围是分量/校正块 |
| CG/PCG | `cg_solve`、`pcg_solve` | 从零初值求解 SPD 线性系统 | 零 RHS 与真实退出残差已修复；仍缺结构化终止状态 |
| 配子/单倍型关系矩阵 | 无 | 无 | 明确的功能缺口 |
| 通用交换输出 | CSV、NPY+ID sidecar、带版本元数据的 NPZ | 自定义稠密格式 | 三种格式可用；尚无 BLUPF90、HIBLUP、ASReml 等专用稀疏/三元组适配器 |

当前稠密产物 kind 为 `A`、`D_A`、`G`、`D_G`、`E`、`H`、`H_D` 及对应的 `*_inverse`。A、D_A、G、D_G、H、H_D 的逆有专用入口，E 的逆使用通用入口；两类入口都能保留 ID 并输出 CSV、NPY+ID sidecar 或 NPZ。CSV 和 NPY 是数值交换格式；NPZ 是自包含、可审计格式，必含 `matrix`、`ids` 和 JSON metadata 标量，metadata 必含 `format="Quantitative Genetics Matrix Toolkit"` 与 `format_version=1`。当前矩阵指纹 v2 对 ID 顺序、精确 dtype 和小端规范数值字节做 SHA-256，不再通过 float64 转换而丢失大整数差异；产物指纹再覆盖 kind 与完整 metadata。该机制用于损坏和错配检测，不是带密钥的真实性签名。该 schema 仍是 Quantitative Genetics Matrix Toolkit 自有格式，不能冒充目标育种软件的专用输入格式。

### 2.1 专用稠密逆调用面

Python 端直接返回可继续传给下游或 `.save()` 的 `RelationshipMatrix`：

```python
from qgmatrix import (
    build_a,
    build_a_inverse,
    build_da,
    build_da_inverse,
    build_dg,
    build_dg_inverse,
    build_g,
    build_g_inverse,
    build_h_inverse,
    build_hd_inverse,
)

A = build_a("data/pedigree.txt")
A_inv = build_a_inverse("data/pedigree.txt")
D_A = build_da("data/pedigree.txt")
D_A_inv = build_da_inverse("data/pedigree.txt", inverse_method="auto")
G = build_g("data/geno", bending_val=0.01)
G_inv = build_g_inverse("data/geno", bending_val=0.01)
D_G = build_dg("data/geno", bending_val=0.01)
D_G_inv = build_dg_inverse("data/geno", bending_val=0.01)
H_inv = build_h_inverse(A, G, additive_inverse=A_inv, genomic_inverse=G_inv)
H_D_inv = build_hd_inverse(
    D_A,
    D_G,
    pedigree_inverse=D_A_inv,
    genomic_inverse=D_G_inv,
)
H_inv.save("output/H_inverse.npz")
H_D_inv.save("output/HD_inverse.npz")
```

CLI 端的对应入口均要求显式输出路径；single-step 的分量逆文件是可选的，未给出的分量使用严格 Cholesky：

```bash
qgmatrix build_A_inverse --pedigree data/pedigree.txt --out output/A_inverse.npz
qgmatrix build_DA_inverse --pedigree data/pedigree.txt --method auto --out output/DA_inverse.npz
qgmatrix build_G_inverse --bfile data/geno --bending 0.01 --method auto --out output/G_inverse.npz
qgmatrix build_DG_inverse --genotype data/geno --bending 0.01 --method auto --out output/DG_inverse.npz
qgmatrix build_H_inverse --amatrix output/A.npz --gmatrix output/G.npz --ainverse output/A_inverse.npz --ginverse output/G_inverse.npz --out output/H_inverse.npz
qgmatrix build_HD_inverse --damatrix output/DA.npz --dgmatrix output/DG.npz --dainverse output/DA_inverse.npz --dginverse output/DG_inverse.npz --out output/HD_inverse.npz
```

这些命令不会创建稀疏/因子化产物；每个 `--out` 仍写出完整 O(n²) 逆。H/H_D 的专用直接逆命令有意没有 `--lambda-reg` 或 pinv fallback。

### 2.2 当前 auto 边界与残差质量门

下表是发布可依赖的确定性选择契约。`n` 为个体数；`k` 为 D_A 中无序完整双亲类数；G 的 `q` 为均值填补、中心化后非零的标记列数；D_G 的 `q` 为非零 Vitezica 编码列数；`delta=bending_val+lambda_reg`。

| 专用逆入口 | `auto` 的当前确定性边界 |
|---|---|
| A⁻¹ | 无后端 auto；固定使用 Henderson 直接累计 |
| D_A⁻¹ | `k=0` 用解析对角路径；`2k<n` 用 `full_sib`；`2k>=n`（含等号）用 Cholesky |
| G⁻¹ | 先要求 `delta>0`；`2q<n` 用 Woodbury；`2q>=n`（含等号）用 Cholesky；`delta=0` 直接拒绝 exact inverse |
| D_G⁻¹ | `delta=0` 用严格 Cholesky；`delta>0` 且 `2q<n` 用 Woodbury；`delta>0` 且 `2q>=n` 用 Cholesky |
| H⁻¹/H_D⁻¹ | 顶层没有 Cholesky/Woodbury auto；`tau=0` 要求 `omega<1`，此时基因组逆分量标为 unused；其余缺失分量使用零 ridge、无 pinv fallback 的严格 Cholesky |

`2q<n` 和 `2k<n` 是稳定、可复现的维度政策，不是所有 BLAS、线程数和硬件上的实测速率交叉点。显式选择后端时实现服从调用者选择，但仍执行该后端的数学前置条件；不会因失败静默切换算法。

包级 `RelationshipMatrix.inverse`、`invert_matrix`、六个专用逆构建器及对应 CLI 的 exact 结果默认使用 `max_residual=1e-8`。对 `R=K_target K_inverse-I`，发布门同时要求 `max(abs(R))<=max_residual` 与 `||R||_F/sqrt(n)<=max_residual`；Cholesky、Woodbury 或 Henderson 成功但残差超门，仍必须拒绝结果。应优先修复尺度/条件数或增加科学上合理的 ridge，只有审阅完整诊断后才允许放宽阈值。float32 目标常受单精度舍入上限影响而不能通过 `1e-8`，实现不自动放宽；使用者应审阅两个残差后显式设置阈值（常见约 `1e-6`，但依问题而定）。秩亏 pinv 不接受 exact-identity 门，因为 `K K^+` 本来不等于 I，但其 method、rank 和 identity residual 必须保留。

H⁻¹/H_D⁻¹ 为避免先物化 H/H_D，只把同一阈值用于已有诊断的分量逆或内部计算的分量逆，并检查最终基因型 precision 块；它不提供全局 `||H H^-1-I||` 证书。显式信任无诊断旧产物时，`max_residual` 也无法替调用者补造证据。NPZ 重载会重新执行记录诊断与阈值的一致性检查，但不会代替基于原矩阵重新计算残差。

当前实现不包含多倍体、maternal、X 染色体、metafounder、APY、稀疏 A 逆、外部基础群频率、标记权重或完整 marker QC 管线。它们应作为新增能力规划，不能在本轮拆分中被表述为已有功能。

## 3. Phase 0 机械拆分的历史冻结基线

> 本节记录拆包时的 characterization 基线，不是当前 API 契约；第 1.1 节的 Phase 1 修复已按测试批次有意改变其中若干行为。

### 3.1 为什么第一步只做机械拆分

当前两个源码文件同时承担输入读取、数据清理、矩阵公式、数值线性代数、输出和 CLI 调度。若在拆分过程中同时修改公式、默认参数或异常策略，发生结果变化后将无法区分是模块搬迁错误还是科学语义修复。

阶段 0 的通过条件是：相同输入、相同参数和相同依赖版本下，新入口与旧入口的数值结果、ID 顺序和默认参数保持一致。这里的“保持一致”是搬迁基线，不代表旧行为科学上正确；第 1.1 节列出的后续批次随后有意迁移了 H 默认值、输入错误行为和求逆策略，并为每项增加了新旧对照测试。

### 3.2 Phase 0 当时冻结的行为

- A 的递推、输出 ID 顺序及基础个体假设保持不变。
- D_A 保持现有非近交公式和固定对角 1，不在搬迁时引入新的近交定义。
- G 仍使用当前样本频率、缺失均值填充和默认 ridge；全缺失位点问题留到独立修复。
- D_G 的 BED/CSV 分支暂不合并，CSV 固定 `0.001 I` 的行为先由 characterization test 记录。
- E 仍对传入的 G 直接逐元素平方，即使该 G 已包含 ridge。
- H/H_D 仍保留当前 `lambda_reg=1e-4` 默认值和现有分块计算路径。
- `safe_inv_spd` 的默认 λ 和伪逆回退暂不改变，但新模块中必须保留醒目的风险说明。
- CLI 子命令、文件命名和 NPY ID companion 约定保持不变。

后续改变上述输出时必须作为可识别的维护批次，并配套公式说明、迁移说明和新旧结果对照；当前完成项见第 1.1 与第 4 节状态标记。

## 4. 正确性风险

### 4.1 P0：科学发布或生产分析前必须解决

#### P0-1（canonical 默认已解决）：H/H_D 的隐藏正则化破坏标准 Martini 分块关系

**已验证事实。** `qgmatrix/single_step.py` 的 `HMatrixBuilder.compute`（来自原 `build_all_matrices.py` 的同名实现）用 `(A22+lambda I)^{-1}` 和 `(G22+lambda I)^{-1}` 构造 H22 和投影，但随后仍从原始 A 出发并减去原始 A22。标准公式要求：

```text
H22 = (tau G^{-1} + (1-omega) A22^{-1})^{-1}
P   = A12 A22^{-1}
Delta = H22 - A22
```

本次临时小样例中，`lambda_reg=0` 的实现与显式构造
`inv(A^{-1} + embed(tau G^{-1} - omega A22^{-1}))` 的最大绝对差为 `6.66e-16`。当 `lambda_reg=1e-4` 时，实现与“只对 G 做显式 ridge、A 保持原定义”的目标最大差为 `4.50e-5`，且默认 `tau=omega=1` 时 `diag(H22-G)=1e-4`。

**本轮处理。** 公开默认现为 `lambda_reg=0`，并由非平凡系谱黄金矩阵及直接 H 逆恒等式覆盖；CLI 也公开同一参数。正值仍精确保留旧版双块 ridge，只用于结果迁移。G 的 ridge、真正特征值 bending 和向 A22 调谐仍应在后续作为显式、带元数据的变换分层。

#### P0-2（已解决）：全缺失 SNP 会改变 G 和 D_G 的缩放

**已验证事实。** `calculate_allele_frequencies` 将全缺失 SNP 设为 `p=0.5`，该位点编码贡献随后被置零，却仍给 G 分母增加 `0.5`、给 D_G 分母增加 `0.25`。临时三样本测试中，仅增加一个全缺失 SNP 就使 `G[0,0]` 从 `2.0` 降到 `1.0`，使 `D_G[0,0]` 从 `1.0` 降到 `0.5`。

**本轮处理。** 全缺失位点已有共同观测 mask，并从编码贡献和分母同时排除；非法/非有限剂量与全零信息标记集明确报错。完整 MAF/call-rate/HWE 流水线和 QC 元数据仍待实现。

#### P0-3（新接口已解决）：`safe_inv_spd` 可对非对称输入静默返回错误结果

**已验证事实。** `qgmatrix/linalg.py` 的 `safe_inv_spd`（兼容入口仍由 `matrix_inverse.py` 导出）不检查方阵、对称性和有限值。SciPy Cholesky 只使用指定三角区，因此非对称输入可能“成功”但求解的是另一个对称矩阵。本次对
`[[2, 100], [0, 2]]` 的测试返回约 `0.5 I`，而原矩阵残差 `||K K_inv-I||_F` 约为 `50`。

**本轮处理。** `invert_spd` 对非空方阵、有限实数、对称性和 λ 做分块校验，默认 Cholesky 失败即报错；显式 `fallback="pinv"` 返回 method、λ、秩和真实目标残差，且秩复用伪逆分解。`safe_inv_spd` 保留旧返回类型/default/fallback 一个兼容周期，但也会先拒绝无效或非对称输入。

#### P0-4（稠密矩阵入口已解决）：ID 契约不足以保证矩阵按同一个体对齐

**已验证事实。** H 先把共同 ID 转为字符串，却使用未规范化的原始 ID 创建 map；整数 ID 会触发 `KeyError`。重复 ID 会被字典覆盖。CSV 路径只取行标签，不验证列标签集合和顺序，因此可把列已置换的矩阵当成正确输入。

**本轮处理。** 共享校验器现覆盖方阵、行列 ID 顺序、规范化唯一性、维度、有限实数与容差内对称；CSV 保留文本 ID，H 正确处理整数 ID 并拒绝 G 中不存在于 A 的个体。未来稀疏格式必须复用同一 ID 契约。

#### P0-5（已解决）：G 的通用稠密入口无法利用基因型低维因子

**已验证事实。** 一个已经物化或从文件加载的 G 只保留 n×n 数值，不再包含构建它的中心化基因型因子 Z，因此通用 `RelationshipMatrix.inverse()`、`invert_matrix` 和 CLI `invert` 不能从 G 恢复 Woodbury 分解。把通用 CG/PCG 称作“构建 G 逆”也不准确：它们只对给定右端项求解 `Gx=b`。

**本轮处理。** 新增仅接受 PLINK 源的 `build_g_inverse`、低层 `build_g_inverse_vanraden` 和 CLI `build_G_inverse`。设 Z 是 n×q 的均值填补、中心化后非零标记列，VanRaden 缩放为 s，总 ridge 为

$$
\delta=\mathtt{bending\_val}+\mathtt{lambda\_reg}.
$$

它们构建的精确目标为

$$
G_\delta=\frac{ZZ^\mathsf T}{s}+\delta I_n,
\qquad
G_\delta^{-1}=\frac{1}{\delta}\,\left[I_n-Z\left(Z^\mathsf TZ+s\delta I_q\right)^{-1}Z^\mathsf T\right].
$$

右式要求 δ>0。这里 q 是经过剂量校验、缺失值均值填补和中心化后确实非零的列数；它不是 PLINK 原始 SNP 数，也不是仅有观测值的位点数。剔除零中心化列只缩小对偶矩阵，不改变公开 G 契约中的缩放 s。

专用精确逆入口首先要求 δ>0：样本中心化保证常数向量位于未正则化 G 的零空间，因此 δ=0 时不存在精确完整逆，`auto`、显式 `cholesky` 和显式 `woodbury` 都直接拒绝。通过该前置条件后，固定 `auto-v1` 策略只在 `2q<n` 时选择 Woodbury；`2q=n` 的等号边界和 `2q>n` 均选择 Cholesky。显式后端服从用户选择，不静默切换。选择策略、请求/实际后端、选择原因、n/q、s、总 ridge、秩和真实算子残差会进入 `RelationshipMatrix` 元数据或诊断，NPZ 可完整保存。

#### P0-6（已解决）：不能把分量伪逆代入 canonical single-step 精度恒等式

**已验证事实。** 对 `K_base=A, K_genomic=G` 或 `K_base=D_A, K_genomic=D_G`，令 `K_base22` 为按基因型 ID 取得的系谱矩阵主子块，canonical 直接逆为

$$
K_H^{-1}=K_{base}^{-1}+E_g\left(
\tau K_{genomic}^{-1}-\omega K_{base22}^{-1}
\right)E_g^\mathsf T.
$$

这里 `K_base22^-1` 是主子矩阵的逆，不是从 `K_base^-1` 切出的主块。该恒等式来自 canonical Martini 分块构造，仅在三个分量都是真正可逆、且逆与输入矩阵完全对应时成立。一般而言，分别替换为 Moore–Penrose 伪逆后，右式不等于完整 H/H_D 的 Moore–Penrose 伪逆。

**本轮处理。** `build_h_inverse`、`build_hd_inverse` 与两个 CLI 直接组装上述 precision correction，不先构造 H/H_D。缺失分量只用 `lambda_reg=0, fallback="raise"` 的严格 Cholesky；带结构化诊断的 pinv 或非零 inverse ridge 分量会被拒绝。预计算 A/G/D_A/D_G 逆默认还要通过完整矩阵或规范化系谱/基因型源指纹核验，A22/D_A22 核对实际主子矩阵指纹，防止相同 ID、不同源数据被静默混用。旧产物和裸数组缺少这种 provenance，只有调用者独立确认后才能显式设置 `trust_provided_inverses=True`。公开 API 不提供 legacy `lambda_reg`，因为旧 H/H_D 构建器的正 lambda 同时改变多个块，右式不是那个目标的精确逆。

直接结果只记录分量诊断和校正块范数，不伪造全局 `||K_H K_H^-1-I||`：计算这个证书需要物化 K_H，会抵消直接路径的主要收益。需要整个 legacy ridged H/H_D 或 Moore–Penrose 结果时，应先构造那个完整矩阵，再显式使用通用逆 API。

### 4.2 P1：首个稳定版前应解决

#### P1-1：D_A 不是一般近交群体的完整显性关系矩阵

**已验证事实。** 当前非对角公式和固定对角 1 与当前 AGHmatrix 的 C++ 实现形式一致，且全同胞小样例得到预期的 `0.25`。但源码和 README 均承认它忽略完整近交影响。对双亲均已知的 i、j，当前目标为

$$
(D_A)_{ij}=\frac14\left(
A_{s_i s_j}A_{d_i d_j}+A_{s_i d_j}A_{d_i s_j}
\right),\qquad (D_A)_{ii}=1.
$$

**本轮逆路径。** `build_da_inverse` 按相同无序双亲对分成 k 个类。类 g 大小为 n_g、类关系为 c_gh 时，`D_A+lambda I` 的正交类均值系统满足

$$
B_{gg}=1+\lambda+(n_g-1)c_{gg},\qquad
B_{gh}=\sqrt{n_gn_h}\,c_{gh},
$$

类内对比特征值为 `1+lambda-c_gg`。分解 B 并展开均值/对比得到当前完整动物 D_A 目标的精确稠密逆；缺失任一亲本的孤立行按 `1/(1+lambda)` 解析处理。auto 仅在 `2k<n` 时选择该路径，等号和更大 k 选择完整 Cholesky。复杂度量级为 O(n²+k³)，但输出仍为 O(n²)。显式 `fallback="pinv"` 会在 SPD 路径失败后物化完整 D_A 再求 pinv，因此不应宣称为压缩优化。

**科学边界。** [Hoeschele 与 VanRaden 1991](https://doi.org/10.3168/jds.S0022-0302(91)78203-9) 的快速结果针对增广的 sire×dam subclass 效应精度；该联合模型可以稀疏构造，但把 subclass 边缘化到完整动物层通常需要 Schur 补并产生稠密矩阵。不能把其“增广子类精度”直接表述为一般动物 D_A⁻¹，更不能据此声称已解决近交 D_A。建议将方法名和文档限定为 `cockerham_noninbred`；检测到非零近交系数时至少发出结构化警告，完整近交/Jacquard 定义作为另一算法实现。

#### P1-2：原始关系矩阵和数值稳定化矩阵没有分层

**已验证事实。** G 默认加 `0.01 I`，代码称其为 bending，但它实际是固定 ridge；E 随后对这个 G 平方。H 的内部 ridge 已改为默认 0，NPZ 也会记录这些参数，但 raw、调谐、ridge 与真正特征值 bending 仍未成为独立的数据类型和变换步骤。

建议明确区分 `G_raw`、`G_tuned`、`G_ridged`、`G_bent` 和 `G_for_inverse`，每次变换记录参数。E 默认应使用哪一种 G 必须由公开契约决定。

#### P1-3：等位基因频率来源和输入域未冻结

**部分已解决。** 当前仍只能从参与构矩阵的样本估计 p，不能传入基础群或外部频率；但基因型现已严格限制为 `{0,1,2,missing}`，非法值带位置报错，全单态/全缺失输入有明确错误。

后续 API 应显式支持 `frequency_source=sample|provided`，保存使用的频率向量，并拒绝越界、非整数和非有限剂量。

#### P1-4：G 与 A22 缺少明确的尺度调谐策略

**实现推断。** Martini 公式能接受任意给定 G，但样本频率构造的 G 与基于基础群的 A22 未必处于相同均值和尺度。当前没有“不调谐/线性调谐/ridge/blend”的显式选择，可能影响 H、方差组分和育种值膨胀。

**待验证。** 需要用合成谱系和真实数据分别比较不调谐、`alpha + beta G` 对齐 A22 以及目标软件的惯用策略。

#### P1-5（已解决）：D_G 的 CSV 与 BED 分支不是同一算法契约

**本轮处理。** CSV 按每个位点实际观测样本计算频率并正确均值填充；CSV 与 BED 现共用显式 `bending_val`，默认均为 0。等价剂量输入在相同参数下得到同一 D_G；旧 CSV 固定 `0.001 I` 的结果可显式传 `bending_val=0.001` 复现。

源感知 `build_dg_inverse` 同时接受 CSV 和 PLINK。令 W 为 q 个非零 Vitezica 编码列、s_D 为当前缩放、`delta=bending_val+lambda_reg`；δ>0 时 Woodbury 对偶系统为 `W'W+s_D*delta*I_q`。auto 仅在 δ>0 且 `2q<n` 时选 Woodbury；δ=0 时保留严格 Cholesky，因为 D_G 在 W 满行秩时可能正定。零 ridge 秩不足会明确失败，不会静默转为 pinv；有意求伪逆必须物化 D_G 后调用通用 API。

#### P1-6：配子关系矩阵和主流软件导出尚未实现

**已验证事实。** 仓库没有配子/单倍型关系矩阵，也没有 BLUPF90、HIBLUP、ASReml 等常用矩阵或逆矩阵格式。新增前应先定义生物学对象、倍性、相位要求、ID 编码和目标软件格式，避免只增加一个含糊的 `gametic` 名称。

### 4.3 P2：可维护性和稳健性改进

- **部分已解决：** 零右端项现报告 0，所有其他退出路径会用一次额外 `matvec(x)` 重算真实残差；仍没有独立收敛/breakdown 状态码。
- **实现推断：** CG/PCG 未检查 `p^T A p > 0`、`r^T M^{-1}r > 0` 和有限值，Jacobi 对角使用绝对值会掩盖非 SPD 输入。
- **部分已解决：** `use_float32` 现使用局部工作矩阵，不再永久改变 builder；部分中间量仍为 float64，实际精度和内存收益仍需系统基准。
- **已解决：** 已知系谱表头、缺失/保留 ID、重复 ID、自亲和任意亲子环现明确拒绝；深系谱用迭代拓扑算法，不再修改全局递归限制。
- **已解决：** pipeline 在执行 stage 或创建输出目录前预检输入；合法单源仍可运行部分流水线，缺失/不完整输入和无产物配置会抛明确异常，不再以成功状态静默结束。

## 5. 性能与可扩展性审计

以下复杂度主要是**实现推断**，不能替代同口径基准。这里的优先级针对“把高效关系矩阵包用于大规模生产并发布性能声明”的目标，而不是针对当前机械拆分是否可以合并。

| 优先级 | 路径 | 复杂度/峰值来源 | 维护建议 |
|---|---|---|---|
| P1 | A | 稠密 `n×n` 存储为 O(n²)，逐个体填行总体 O(n²) | 保留稠密参考实现；大规模下优先直接 A⁻¹ 或后续算子接口 |
| P1 | 专用 A⁻¹ | Henderson 累计本身是局部稀疏更新；当前亲本近交递推、结构化残差和完整输出使总体为 O(n²) | 已消除通用 O(n³) 分解；后续增加稀疏/三元组输出以避开 n² 下界 |
| P1 | D_A | A 与 D 仍为 O(n²)；四个完整 n² 高级索引临时量已改为最多 512 行的块 | 下一步考虑三角存储；用基准确认块大小 |
| P1 | 专用 D_A⁻¹ | `full_sib` 为 O(n²+k³)，完整 Cholesky 为 O(n³)；两者都返回 n²，pinv 回退会物化完整目标 | auto 固定 `2k<n`；只对当前非近交 D_A 声称精确，不把 Hoeschele 增广子类精度当成同维动物逆 |
| P1 | G | SNP 分块读取，但每块执行 `Z Z'`，总计算约 O(n²m)，最终仍需 O(n²) | 使用 BLAS 线程基准；为大 n 设计块输出、低秩或算子接口 |
| P1 | 源感知 G⁻¹ | Cholesky 为 O(n³)；Woodbury 为 O(n²q+nq²+q³)，工作集含完整 n² 输出及 n×q、q×q 因子 | auto-v1 仅在 δ>0 且 2q<n 时选 Woodbury；等号用 Cholesky，仍须对完整输出做内存预检 |
| P1 | D_G | 与 G 同阶；p/q `tile` 已改为广播与原位条件赋值 | 继续测量编码块与 GEMM 的峰值；BLAS 核不重写 |
| P1 | 源感知 D_G⁻¹ | Cholesky 为 O(n³)；正 ridge Woodbury 为 O(n²q+nq²+q³)；零 ridge 只能严格 Cholesky | auto 固定“δ>0 且 `2q<n`”；零 ridge 秩不足明确失败，pinv 走通用接口 |
| P2 | E | O(n²) 时间和额外 O(n²) 输出 | 明确是否允许受控的 out 参数；默认不得覆盖输入 G |
| P1 | H/H_D | A22/G22 稠密求逆约 O(g³)，仍需 Delta、Proj、H12/H11 和完整 H；无用外层引用已及时释放 | 下游需要 precision 时改用专用 H⁻¹/H_D⁻¹，不必构造原矩阵 |
| P1 | 专用 H⁻¹/H_D⁻¹ | 已有 exact 分量时组装为 O(n²+g²)；缺失分量的严格 Cholesky 仍可达 O(n³)；完整输出为 n² | 优先复用专用 A/D_A/G/D_G 逆；后续增加独立稀疏 correction/因子化产物 |
| P0 | 完整逆 | Cholesky/伪逆和残差证书约 O(n³)；严格 Cholesky 将 Fortran target 原位复用为 factor、将 identity RHS 覆盖复用为 inverse，并按条带重建残差，主要常驻量约为调用方输入 + work/factor + inverse 三个 n²（另有有界条带和库内部临时） | 设置规模警戒和内存预估；优先 solve/operator，不把完整逆作为默认流程 |
| P2 | I/O | CSV 数值列直接解析；NPY 避免文本开销；NPZ 提供自包含数组与 JSON 元数据（当前使用 `np.savez`，不声称压缩）；源感知基因组产物额外顺序读取源文件一次生成 SHA-256 provenance | 大矩阵按实测选择 NPY/NPZ；CSV 仅用于小型检查和交换；后续可把语义摘要累计并入既有 PLINK 分块读取 |

G/D_G 的 Woodbury 路径分别先形成 q×q 的 `Z.T @ Z + s*delta*I` 或 `W.T @ W + s_D*delta*I`，对它做 Cholesky，再经三角求解形成 n×n 校正项；主要阶段为 O(nq²)、O(q³) 和 O(n²q)。它不先物化源 G/D_G，但输出本身仍有 n² 个 `float64`，理论最低存储为 `8*n*n` 字节；连同编码因子和 Gram 因子，工作内存量级为 O(n²+nq+q²)。因此 `2q<n` 只是稳定、可复现的算法选择政策，不是所有硬件上的速度交叉保证。

同理，全同胞压缩将 D_A 的分解维度从 n 降到 k，`2k<n` 只是确定性选择政策而不是所有机器上的速度交叉点；canonical single-step 路径避免构造 H/H_D，但二者都必须展开完整 n×n 逆。任何“避开求逆”或“低维分解”的表述都不能误导为输出低于 O(n²)。跨机器结论仍须冻结 BLAS/LAPACK、线程数、数据布局、I/O 边界和峰值内存口径后测量；本项目继续调用 NumPy/SciPy 的 BLAS/LAPACK，不重写 GEMM、Cholesky、三角求解或 SVD。

2026-09-09 的本地同口径验证使用 Windows 11、i5-12600KF、OpenBLAS 4 线程、n=2000 float64，并以 5 个独立进程交替比较完整 `invert_spd`（都包含校验和残差）。旧式复制路径与当前复用路径的中位时间为 0.3341 s / 0.3408 s，调用增量峰值 RSS 为 157.29 / 92.09 MiB，即峰值增量下降约 41.5%，时间基本持平。该记录只证明此环境中的内存副本收益，不构成跨机器加速声明。

README 中已有历史性能数字，但 Python/R 的输入处理、ID 范围、正则化和计时边界不完全一致。修复口径前不能把历史加速倍数作为发布承诺。

## 6. 必需的数值基准与回归测试

### 6.1 本地确定性测试

1. **A/A⁻¹：** 基础个体、单亲未知、亲子、半同胞、全同胞、近交后代；把 Henderson 结果与同一 tabular A 的直接逆比较，并覆盖父母补全、任意输入行序、重复 ID、环和真实 ID `0`。
2. **D_A/D_A⁻¹：** 手算非近交关系；比较 `full_sib`、Cholesky 与直接逆，覆盖无完整双亲类、单例类、重复全同胞、缺失亲本、`2k<n`、`2k=n`、`2k>n`、正 ridge 和显式 pinv 回退。
3. **G/D_G：** 穷举或覆盖 0/1/2 的小型矩阵，手算 p、编码和分母；验证等位基因翻转、SNP/个体置换和不同 block size 不改变按 ID 对齐后的结果。
4. **缺失/QC：** 随机缺失、整列缺失、整列单态、全数据单态、NaN/Inf、非法剂量；G 与 D_G 必须共享同一个保留位点清单。
5. **G⁻¹：** 对相同 Z、s 和总 ridge，强制 Cholesky 与 Woodbury 分别和直接逆比较；覆盖 `2q<n`、`2q=n`、`2q>n`、零中心化列、`bending=0/lambda>0` 及总 ridge 为零时的明确拒绝，核对 auto-v1 方法和真实残差。
6. **D_G⁻¹：** 对等价 CSV/PLINK 输入比较 Cholesky、Woodbury 和直接逆；覆盖零/正总 ridge、选择器 q=0、`2q<n`、`2q=n`、`2q>n`、显式零-ridge Woodbury 拒绝，以及零-ridge 满秩成功/秩不足失败。
7. **H/H⁻¹：** 对随机 SPD A/G 比较完整 H 的直接逆与
   `A^{-1}+embed(tau G^{-1}-omega A22^{-1})`；覆盖一般权重、ID 置换、部分基因型覆盖、预计算分量复用、A22 主子块语义、错源指纹、显式 trust、component pinv/ridge 拒绝和 CLI 输出。
8. **H_D/H_D⁻¹：** 使用定义一致、尺度一致的 D_A/D_G 重复 canonical 直接逆恒等式、分量 provenance、ID 对齐和失败语义。
9. **E：** 验证 Hadamard 定义、对称性、Schur 乘积下的半正定性及选定归一化；确认 ridge 不会非预期传播。
10. **通用逆：** 良态/病态 SPD、奇异、非对称、非有限和不定矩阵；精确逆检查左右残差，伪逆检查四个 Moore–Penrose 条件。
11. **输出契约：** 每个专用/通用逆均覆盖内存函数调用以及 CSV、NPY+IDs、NPZ 写出/重载；NPZ 核对请求后端、实际后端、边界原因、维度、来源 provenance，并拒绝语义损坏的专用诊断。
12. **CG/PCG：** 零 RHS、初始即收敛、最大迭代、breakdown、非 SPD 和递推残差漂移；最终必须重算真实残差并返回状态。

本轮最终自动化测试通过数以最终 CI 为准。文档中的测试清单是覆盖要求，不以预填数字替代 CI 证据。

### 6.2 跨软件小型黄金测试

- 与固定版本 AGHmatrix 比较 A、非近交 D_A、VanRaden G、Vitezica D_G 和 Martini H，并逐项核对专用完整逆与参考矩阵的直接逆。
- 比较前必须冻结同一输入个体、标记 QC、等位基因方向、频率来源、正则化、矩阵尺度和 ID 顺序。
- 逐元素误差之外，还要比较 trace、平均对角/非对角、最小特征值、秩、条件数、对称误差和 inverse identity 残差；H/H_D 直接逆若不物化原矩阵，只报告分量证书，不冒充全局残差。
- AGHmatrix 只作为兼容目标之一；与它一致不能替代对原始论文公式和性质的验证。

## 7. 分阶段维护路线

### 阶段 0：机械拆分与 characterization（已完成）

- 按输入/系谱/基因组/单步/求解/IO/CLI 拆分模块。
- 保持旧函数签名、默认参数、输出 ID 顺序和数值结果。
- 为每个旧入口记录 characterization tests，包括已知缺陷的现有输出。
- 本阶段先冻结公式、默认 λ、BED/CSV 分支和异常策略；后续有意迁移均分批新增测试。
- 本阶段不需要 HPC4；本地小矩阵足以发现搬迁回归。

### 阶段 1：输入契约与安全性（首批完成）

- 已统一 ID、矩阵形状、行列标签、数值域、有限值、对称性和谱系 DAG 校验；后续稀疏/软件格式继续复用。
- 已引入明确异常和 NPZ 产物 schema，保存矩阵方法、构建参数、来源与逆诊断；pipeline 输入失败语义已收紧，频率向量、QC mask 和结构化产物 manifest 仍待实现。
- 将行为变化写入迁移说明；涉及包身份和持久化协议的硬切必须提升次版本，并提供从 CSV/NPY 或原始输入重建的迁移路径。

### 阶段 2：数学语义修复（P0 子集完成）

- 已记录 ridge/bending 与 inverse 参数；raw matrix、尺度调谐、ridge、真正特征值 bending 和 inverse target 仍需进一步类型化分层。
- 全缺失位点分母已修复；D_G 输入后端的 ridge 语义已统一。
- H/H_D canonical 默认已满足选定公式；专用 H⁻¹/H_D⁻¹ 已直接实现 block-precision 恒等式，并拒绝 component pinv/非零 inverse ridge；一般权重下的正定域与调谐策略仍待正式化。
- 当前 D_A 的精确全同胞类压缩逆已落地，但仍须限定非近交适用范围，另行评估完整近交显性关系。
- 严格 inverse 状态与残差证书已完成；源感知 G⁻¹/D_G⁻¹ 已增加精确 Woodbury 与确定性 auto 策略，Henderson A⁻¹ 已消除 O(n³) 分解；CG/PCG 状态仍待重设计。

### 阶段 3：性能路径与软件兼容

- 增加稀疏/三元组 A⁻¹、独立 single-step 校正块、matrix-free solve、因子化产物和块输出；现有 Henderson 与 canonical 接口仍只交付完整稠密矩阵。
- G⁻¹/D_G⁻¹ 的源感知 Cholesky/Woodbury 路径、D_A⁻¹ 的全同胞类压缩路径已经落地；完整稠密输出仍为 O(n²)，后续 matrix-free solve 或因子化产物不能与本轮完整逆接口混为一谈。
- 实现 BLUPF90/HIBLUP/ASReml 所需的 ID 映射、索引基准、上下三角和稀疏三元组格式。
- D_A 临时矩阵分块、D_G 广播、专用逆的降维分解均已完成；下一步用 profiling 选择块大小并测量 BLAS 线程调度，不重写 GEMM/LAPACK 核。
- 保留 Python 参考 API；只有 profiling 证明 Python 控制流是热点时，才将系谱递推、编码或块调度迁到 Rust/PyO3。G/D_G 的核心 `Z @ Z.T` 已由 BLAS 执行，不能仅凭语言标签假定重写会更快。
- 为拟新增的配子、单倍型、多倍体或其他矩阵分别撰写算法提案和黄金样例。

### 阶段 4：规模验证与发布基准

- 固定数据快照、源码哈希、运行时、线程、资源、命令、输出和科学验证器。
- 比较构建时间、峰值内存、数值一致性、矩阵性质和下游模型结果。
- 只有这一阶段通过后，才发布相对 AGHmatrix 或其他软件的性能声明。

## 8. HPC4、IF-REML、HIBLUP 与 BLUPF90 的使用时机

### 8.1 不应使用集群的情况

- 机械拆分、lint、单元测试和小矩阵公式核对。
- 尚未冻结 QC、频率、尺度、正则化或 ID 映射时的“性能比较”。
- 仅为了证明程序退出码为 0；退出成功不等于科学结果正确。

### 8.2 应使用 HPC4 的情况

- 本地黄金测试通过后，测量 n² 内存、O(n²m) 构建和 O(n³) 分解的真实边界。
- 复现病态 G、H/H_D 稳定性、float32/float64 差异和多线程 BLAS 行为。
- 使用不可变、哈希校验的数据快照对比不同实现或软件，并获取调度、资源、峰值内存和结构化科学验证证据。

按 `if-reml-remote-test` 规范，所有作业只通过 HOM03 提交和控制；每次先动态检查 partition/node/account，单节点运行并优先与数据来源共置。不得在 HOM03 登录 shell 跑重任务，也不得把历史分区、节点或模块版本写死。

### 8.3 IF-REML 的角色

IF-REML 应在矩阵自身黄金测试通过之后使用，用于验证矩阵修复是否改变方差组分、似然、收敛、真残差和资源消耗。它不是判断 A/G/D/H 元素公式正确与否的第一层参考。

每次 IF-REML 对照必须把 solver 退出、科学验证、资源状态和数据完整性分开记录；相同逻辑 case 使用同一哈希数据、相同模型、过滤、初值/停止标准和方差参数化。

### 8.4 HIBLUP 与 BLUPF90 的角色

- **HIBLUP：** 用于验证 HIBLUP 支持的 GBLUP/ssGBLUP、加性/显性及已知方差 MME 结果是否与 Quantitative Genetics Matrix Toolkit 输出一致。
- **BLUPF90：** 用于验证 pedigree renumber、A 逆、single-step 校正块及下游育种值；它尤其适合检查“完整构造 H”与“直接使用 H 逆校正”的等价性。
- 两者都应使用集群提供的固定 Module，并在计算节点记录可执行文件、版本、精确命令、ID 转换和输出 schema。
- 若两个软件结果不同，先排除 ID、频率、QC、尺度、正则化、模型参数化和收敛准则差异，再判断为算法错误。

## 9. 发布门槛

在以下条件全部满足前，仓库应保持“研究代码/实验性”定位：

- P0 问题都有自动化回归和明确 API 语义；
- 维护者已选择并提交明确的开源许可证，且第三方代码/算法来源完成核对；
- 每种公开矩阵都有公式、适用假设、输入 QC、缩放和正则化说明；
- 每个 inverse/solve 结果都能给出方法、状态与真实残差；
- 至少一套小型跨软件黄金数据可在干净环境中复现；
- 大规模性能数据使用同一科学任务、同一输入范围和同一计时/内存口径；
- 输出格式经过目标软件端到端读取，而不只是文件成功写出。

## 10. 主要参考

- VanRaden PM. Efficient Methods to Compute Genomic Predictions. *Journal of Dairy Science* 91:4414-4423, 2008. DOI: <https://doi.org/10.3168/jds.2007-0980>
- Vitezica ZG, Varona L, Legarra A. On the Additive and Dominant Variance and Covariance of Individuals Within the Genomic Selection Scope. *Genetics* 195:1223-1230, 2013. DOI: <https://doi.org/10.1534/genetics.113.155176>
- Martini JWR et al. The effect of the H-inverse scaling factors tau and omega on the structure of H in the single-step procedure. *Genetics Selection Evolution* 50:16, 2018. DOI: <https://doi.org/10.1186/s12711-018-0386-x>
- Henderson CR. A Simple Method for Computing the Inverse of a Numerator Relationship Matrix Used in Prediction of Breeding Values. *Biometrics* 32:69-83, 1976. DOI: <https://doi.org/10.2307/2529339>
- Henderson CR. Best Linear Unbiased Prediction of Nonadditive Genetic Merits in Noninbred Populations. *Journal of Animal Science* 60:111-117, 1985. DOI: <https://doi.org/10.2527/jas1985.601111x>
- Hoeschele I, VanRaden PM. Rapid inversion of dominance relationship matrices for noninbred populations by including sire by dam subclass effects. *Journal of Dairy Science* 74:557-569, 1991. DOI: <https://doi.org/10.3168/jds.S0022-0302(91)78203-9>
- AGHmatrix current source and documentation: <https://github.com/prmunoz/AGHmatrix>
