# qgmatrix 性能实测：原生内核与 x86-64 / aarch64 双平台（2026-11-13）

分支 `perf/native-kernels`（基于 `codex/mature-matrix-api`）。本文记录可选原生
C 内核、BLAS 原语修正与诊断分级改动在两个 CPU 架构上的正确性证据与实测数据，
以及复现命令。

## 平台

| 平台 | 运行方式 | 环境与软件栈 |
|---|---|---|
| HPC4 HET04（x86-64） | HOM03 提交 `het04` 分区 sbatch（16 核 / 28G，账号单节点半资源与 CPU-内存绑定限制） | Linux 7.0.0 / glibc 2.39，Python 3.12.12，numpy 2.3.5，`module load ifblup`（含 pysnptools、pytest），gcc |
| 鲲鹏服务器（aarch64） | `ssh HUAWEI_Wangsonglin` 直接运行，OMP/OPENBLAS 32 线程 | Kunpeng aarch64，192 vCPU / 8 NUMA，Ubuntu 20.04，Python 3.13.9，numpy 1.26.4，scipy 1.15.3，gcc 9.4.2（无 pysnptools，基因型阶段跳过） |
| SCNet 海光分区（x86-64 Hygon） | `ssh scnet`（cancon.hpccube.com:65023）提交 `kshdtest` 分区 sbatch（8 核 / 16G / 1×DCU，分区 QoS 强制每作业至少一张 DCU 卡，纯 CPU 任务照常运行） | Hygon C86 7185 32-core，CentOS 7（glibc 2.17），Python 3.12.16（Miniconda 2023 版 + conda-forge 环境），numpy 2.5.4，gcc 7.3（devtoolset-7） |

## 正确性证据（同一份 C 源码，两平台均 648 passed）

- **HET04/HET01（x86-64）**：`python -m pytest -q` → 648 passed（含原生内核 vs
  NumPy 参考实现的逐元素等价断言；HET01 CentOS7 与 HET04 Ubuntu 两代系统均验证）。
- **鲲鹏（aarch64）**：`python -m pytest -q` → 648 passed（同上）。

等价性要点：tabular A / Henderson A⁻¹ / TDT' 算子与参考实现**逐位相等**（相同
运算顺序）；全同胞展开逐位相等（跨块值用与参考一致的 `sqrt(s_r*s_c)` 除子）。
内核不含任何手写 SIMD intrinsics，跨架构差异完全由 gcc `-march=native`
自动向量化与 BLAS 后端吸收 —— **一份算法同时适配 x86 与 ARM，无需架构分支**。

开发中该测试链在真实执行时抓到并修复了三个仅在原生/规模路径暴露的缺陷：
ParseTuple 实参数量、残差内核正则化项位置（`(K+λI)K⁻¹−I = λK⁻¹` 逐元素成立）、
以及初版 C 残差内核手写 k³ 矩阵乘反被 BLAS 参考路径超越（已删除该内核并
向量化参考实现的元素最大值双循环）。

## x86-64 实测（HET04，16 线程，--compare，中位单次）

| 阶段 | n | 回退 (s) | 原生 (s) | 加速比 |
|---|---|---|---|---|
| A tabular 构建 | 10,000 | 1.76 | 1.37 | **1.29×** |
| A tabular 构建 | 30,000 | 17.6 | 17.3 | 1.02×（带宽持平） |
| A⁻¹ Henderson（含 TDT' 残差） | 10,000 | 5.24 | 2.90 | **1.81×** |
| A⁻¹ Henderson（含 TDT' 残差） | 30,000 | 53.9 | 36.5 | **1.48×** |
| D_A⁻¹ 全同胞压缩 | 10,000 | 20.98 | 2.56 | **8.20×** |
| D_A⁻¹ 全同胞压缩 | 30,000 | 187.5 | 24.5 | **7.67×** |
| G VanRaden（dsyrk，BLAS） | 5,000×20,000 | 5.32 | 5.30 | 1.00×（无回归） |
| D_G Vitezica（dsyrk，BLAS） | 5,000×20,000 | 5.66 | 5.64 | 1.00×（无回归） |
| G⁻¹（cholesky，BLAS） | 5,000×20,000 | 6.86 | 6.81 | 1.01×（无回归） |
| H⁻¹ 组装 strict | 5,000 | 6.57 | 6.53 | 1.01×（无回归） |
| H⁻¹ 组装 relaxed | 5,000 | 6.34 | 6.26 | 1.01×（无回归） |

50k 规模回退基线（HET01 参考节点）：A tabular 67.3 s、A⁻¹ Henderson 242 s、
D_A⁻¹ 全同胞 832 s —— 外推原生路径约 12/165/110 s 量级（未在 28G 内存上限内复测）。

## aarch64（鲲鹏）实测（共享负载，OMP/OPENBLAS=32，--compare）

| 阶段 | n | 回退 (s) | 原生 (s) | 加速比 |
|---|---|---|---|---|
| A tabular 构建 | 10,000 | 8.20 | 6.99 | 1.17× |
| A tabular 构建 | 30,000 | 86.8 | 53.6 | **1.62×** |
| A⁻¹ Henderson | 10,000 | 24.0 | 16.8 | **1.42×** |
| A⁻¹ Henderson | 30,000 | 229.2 | 147.2 | **1.56×** |
| D_A⁻¹ 全同胞压缩 | 10,000 | 133.4 | 108.8 | 1.23× |
| D_A⁻¹ 全同胞压缩 | 30,000 | 3494.7 | 3379.5 | 1.03× |

解读：

- **A/A⁻¹ 内核在鲲鹏上收益更大**（tabular 30k 达 1.62×，x86 同规模仅 1.02×）：
  aarch64 单核较慢、Python 派发开销占比更高，C 内核的相对收益随之放大。
- **D_A⁻¹ 全同胞在 30k 处两版同陷 ~3300 s**：k≈6000 类 → 1800 万类块对，
  每对都是对 7.2 GB 输出矩阵的随机跨步小块写。此时瓶颈是内存子系统而非
  CPU——进程观测到 9.5×10⁷ 次次级缺页（4 KB 页 × 92 万页的输出矩阵），
  C 标量写与 NumPy fancy-index 落到同一吞吐。x86 节点同规模仅 24 s（原生）。
- **THP（透明大页）验证（2026-11-13，经账号授权的免密 sudo）**：鲲鹏默认
  `madvise`，普通大矩阵分配不走大页；临时切到 `always` 后重测原生
  D_A⁻¹ 30k：3379 s → **2379 s（-30%）**，测后已恢复 `madvise`。有帮助但
  远未达到 x86 水平——证实根本瓶颈是"按类对随机跨步写"的访存模式。
  **后续优化方向**：把展开内核从"按类对写块"改为"按目标行填充"（每行顺序
  扫一遍列、按类游标推进），把随机跨步写变为行顺序写——该项在两架构上
  都会进一步放大内核收益。单阶段复测工具：`benchmark/bench_da_stage.py`。
- 共享服务器负载（同机他人作业占 580+ GB 内存与多数核）对绝对时间有显著
  影响；加速比为同机同窗对比，仍然有效。

### 鲲鹏平台大矩阵任务使用前须知（THP 检查）

任何鲲鹏机器上跑大矩阵（n ≥ 2×10⁴ 级稠密输出）之前，先检查透明大页状态：

```bash
cat /sys/kernel/mm/transparent_hugepage/enabled
# 期望 [always]；若为 [madvise]/[never] 且有免密 sudo 授权，可临时启用：
echo always | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
# ……运行大矩阵任务……
# 共享机器务必测完恢复原值：
echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
```

说明：运行时修改即时生效但重启失效，只影响之后的新内存分配；永久生效需
在内核启动参数加 `transparent_hugepage=always`（改 grub + 重启，影响全机
其他用户，须由管理员评估后操作）。无 sudo 权限时，用 `benchmark/
bench_da_stage.py` 类小阶段评估，或联系平台管理员。

## x86-64 海光（Hygon C86 7185）实测（SCNet cancon/kshdtest，8 线程，--compare）

同一份源码在 gcc 7.3 上以 `-march=native` 直接编译通过（无需 znver1 回退），
`pytest -q` → **648 passed**（含原生内核逐位等价断言）。

| 阶段 | n | 回退 (s) | 原生 (s) | 加速比 |
|---|---|---|---|---|
| A tabular 构建 | 10,000 | 4.40 | 4.31 | 1.02× |
| A⁻¹ Henderson | 10,000 | 13.66 | 8.81 | **1.55×** |
| D_A⁻¹ 全同胞压缩 | 10,000 | 47.58 | 7.42 | **6.41×** |
| G VanRaden（dsyrk） | 2,000×4,000 | 1.06 | 1.04 | 1.02× |
| D_G Vitezica（dsyrk） | 2,000×4,000 | 1.09 | 1.06 | 1.03× |
| G⁻¹（cholesky） | 2,000×4,000 | 1.85 | 1.88 | 0.98× |

至此三个 CPU 架构（Intel/AMD 系 x86-64、海光 C86 x86-64、鲲鹏 aarch64）均以
同一份代码通过全部测试；数据文件 `docs/bench-het04-x86.json`、
`docs/bench-kunpeng-aarch64.json`、`docs/bench-hygon-c86.json`。

注意：SCNet cancon 区域系统为 CentOS 7（glibc 2.17），最新 Miniconda 安装器
已要求 glibc ≥2.28，需使用 2023-xx 及更早的安装器版本再从 conda-forge 建
Python 3.12 环境。

## 线程甜点（鲲鹏，dsyrk 6000×2000 / Cholesky 6000）

| OPENBLAS 线程 | dsyrk | GFLOP/s | Cholesky |
|---|---|---|---|
| 1 | 7.67 s | 9.4 | 4.97 s |
| 4 | 1.95 s | 37.0 | 6.32 s |
| 8 | 1.55 s | 46.5 | 5.38 s |
| 16 | 0.64 s | 111.8 | 6.69 s |
| 32 | **0.36 s** | **198.5** | **4.46 s** |
| 64 | 0.43 s | 165.8 | 6.36 s |

结论：鲲鹏 920 上 dsyrk 在 32 线程达峰（~200 GFLOP/s，单线程的 21 倍），
64 线程回落；Cholesky 对线程数不敏感（10–16 GFLOP/s 波动，共享负载下有噪声）。
**建议 `OPENBLAS_NUM_THREADS=32`**。

## 复现命令

```bash
# 目标机器上（集群经 HOM03 提交 sbatch，鲲鹏直接运行）
bash scripts/build_native.sh
python -m pytest -q
python benchmark/bench_kernels.py --pedigree-sizes 10000 30000 \
  --family-size 4 --genotype-sizes 5000 20000 --single-step \
  --compare --output bench_$(uname -m).json

# 线程扫描
for T in 1 4 8 16 32 64; do OPENBLAS_NUM_THREADS=$T python3 thread_sweep.py; done
```

集群侧：代码与 sbatch 位于 `~/HET01/qgmatrix-perf/`（跨节点可见叶目录），
结果 JSON 与 Slurm 日志同目录；鲲鹏侧位于 `~/qgmatrix-perf/`。
