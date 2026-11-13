# qgmatrix 性能实测：原生内核与 x86-64 / aarch64 双平台（2026-11-13）

分支 `perf/native-kernels`（基于 `codex/mature-matrix-api`）。本文记录可选原生
C 内核、BLAS 原语修正与诊断分级改动在两个 CPU 架构上的正确性证据与实测数据，
以及复现命令。

## 平台

| 平台 | 访问方式 | CPU | 内存 | 软件栈 |
|---|---|---|---|---|
| HPC4 HET01（x86-64） | HOM03 提交 `het01` 分区 sbatch | 见作业日志 | 64G（作业申请） | `module load ifblup`（Python/numpy/scipy/pysnptools/pytest），gcc |
| 鲲鹏服务器（aarch64） | `ssh HUAWEI_Wangsonglin` | Kunpeng aarch64, 192 vCPU, 8 NUMA | 753G（共享） | Ubuntu 20.04, Python 3.13.9, numpy 1.26.4, scipy 1.15.3, gcc 9.4.2 |

> 数据待填：两平台的完整 `bench_*.json`（见下文复现命令）。

## 正确性证据

同一份 C 源码（`qgmatrix/_native/native_core.c`，C99+OpenMP、无
intrinsics、`-march=native` 自动向量化）在两平台：

- **HET01（x86-64）**：`python -m pytest -q` → 648 passed（含原生内核 vs
  NumPy 参考实现的逐元素等价断言）。
- **鲲鹏（aarch64）**：`python -m pytest -q` → 648 passed（同上）。

等价性测试要点：tabular A / Henderson A⁻¹ / TDT' 算子与参考实现**逐位相等**
（相同运算顺序）；全同胞展开逐位相等（跨块值用与参考一致的
`sqrt(s_r*s_c)` 除子）；压缩残差在 BLAS 归约顺序差异下 `rtol=1e-10` 一致。

开发过程中该测试链在 aarch64 上抓到并修复了两个仅在原生路径暴露的缺陷：
ParseTuple 实参数量不匹配、以及残差内核把正则化项加错位置
（`(K+λI)K⁻¹−I = λK⁻¹` 逐元素成立，而非仅对角 +λ）。这验证了
"回退实现即正确性基线、双平台必跑"的开发纪律。

## 线程甜点（鲲鹏，dsyrk 6000×2000 / Cholesky 6000）

> 数据待填（OPENBLAS_NUM_THREADS 扫描 1–64）。

## 阶段基准（--compare：NumPy 回退 vs 原生内核）

> 数据待填：两平台 `bench_*.json` 的关键阶段表与加速比。

## 复现命令

```bash
# 目标机器上（集群经 HOM03 提交 sbatch，鲲鹏直接运行）
bash scripts/build_native.sh
python -m pytest -q
python benchmark/bench_kernels.py --pedigree-sizes 10000 30000 \
  --family-size 4 --compare --output bench_$(uname -m).json

# 线程扫描（鲲鹏；x86 用相应核数）
for T in 1 4 8 16 32 64; do OPENBLAS_NUM_THREADS=$T python3 thread_sweep.py; done
```

HET01 作业模板：`~/HET01/HPmatrix_perf/run_perf.sbatch`（het01 分区、
16 核、64G、2h；作业内重新初始化 Modules 并 `module load ifblup`）。
