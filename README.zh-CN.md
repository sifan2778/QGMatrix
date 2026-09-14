# HPmatrix 中文交接说明

HPmatrix 将遗传评估所需的关系矩阵构建、个体 ID 对齐、求逆检查和下游格式衔接组织为一套 Python 工作流。本论文复现版本覆盖 A、G、D_A、D_G、E、H 和 H_D 七类矩阵，同时提供 Cholesky 直接求逆、CG 和 Jacobi-PCG。当前版本不包含 D_E 或 DE。

## 文件结构

- `build_all_matrices.py`：七类矩阵的构建函数和命令行入口。
- `matrix_inverse.py`：直接求逆、CG/PCG 和真实残差检查。
- `examples/`：不依赖外部数据的四个体系谱示例。
- `tests/`：确定性回归测试，覆盖系谱表头、重复 ID、H 结构化逆和 PCG 收敛状态。
- `benchmarks/simulation/`：使用固定随机种子和固定顺序重建 Part 3 模拟数据。
- `benchmarks/rss/`：论文 Part 3 的统一进程级时间、峰值 RSS 测试与作图脚本。
- `results/`：可直接核对的论文小型结果表和性能图。
- `docs/REPRODUCIBILITY.md`：真实数据来源、参数和各实验边界。

大型基因型、模拟 PLINK 文件、生成的稠密矩阵、Slurm 日志和 BLUPF90+ 程序不进入 Git 仓库。

## 环境和自检

论文测试环境为 Python 3.12.12、NumPy 2.3.5、pandas 2.3.3 和 SciPy 1.16.3。HPC4 使用 `ifblup` 模块；AGHmatrix 比较使用 R 4.5.3 和 AGHmatrix 3.0.1。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py' -v
python examples/quickstart.py
```

HPC4 上所有计算命令应在 `srun` 或 `sbatch` 资源分配中执行。登录节点只用于编辑、提交和查看状态。

## 核心用法

系谱文件前三列为 `ID Sire Dam`，允许常见表头；未知双亲为 `0`。PLINK 输入传入不带扩展名的 BED/BIM/FAM 前缀。

```bash
python build_all_matrices.py build_A --pedigree pedigree.txt --out output/A.npy
python build_all_matrices.py build_DA --pedigree pedigree.txt --out output/DA.npy
python build_all_matrices.py build_G --bfile geno --bending 0.01 --out output/G.npy
python build_all_matrices.py build_D --bfile geno --out output/DG.npy
python build_all_matrices.py build_E --gmatrix output/G.npy --out output/E.npy
python build_all_matrices.py build_H --amatrix output/A.npy --gmatrix output/G.npy   --tau 1 --omega 1 --lambda-reg 1e-4 --out output/H.npy
python build_all_matrices.py build_HD --damatrix output/DA.npy --dgmatrix output/DG.npy   --tau 1 --omega 1 --lambda-reg 1e-4 --out output/HD.npy
```

NPY 矩阵必须与同名 `_ids.npy` 一起保存和传递。构建 H/H_D 前检查 ID 唯一性、覆盖率和顺序。`safe_inv_spd` 默认只接受 Cholesky 成功的正定矩阵；确实需要伪逆时必须显式设置 `allow_pinv=True`。

## 已完成的证据

公开猪群数据包含 6,473 个系谱个体、3,534 个基因分型个体和 52,843 个 SNP。七类矩阵与 AGHmatrix 的逐元素 Pearson 相关为 0.9999647–1.0000000。结构化 H 逆的单位阵残差 Frobenius 范数为 4.79×10⁻⁹；Jacobi-PCG 平均真实相对残差为 9.20×10⁻⁸。

三次重复并随机化运行顺序的统一端到端基准显示，HPmatrix 的优势集中在 G 和 D_G：按 wall-clock time 中位数比较，G 快 1.40–2.71 倍且峰值 RSS 低 2.39–33.83 倍；D_G 快 1.23–1.93 倍且峰值 RSS 低 2.05–30.34 倍。A 和 H 的耗时由 AGHmatrix 更低。该比较包含原生输入载入：HPmatrix 分块读取 BED，AGHmatrix 载入基因型 CSV，因此属于实际工作流比较，不是相同内存输入下的纯计算内核比较。

BLUPF90+ 的 t1 分析中，A、G、H 的 EBV Pearson 相关分别为 1.000000、0.999938 和 0.999930，证明输出可衔接下游软件；这不是外部预测准确度评价。

## 当前限制

- 稠密矩阵仍有 O(n²) 内存需求。
- D_A 当前按已验证的非近交参数化实现，不能直接推广到任意近交群体。
- Part 3 每个组合已重复 3 次并随机化运行顺序，但全部测量来自同一 HET01 节点；跨节点复现和相同内存输入下的内核比较仍可补充。
- Part 3 模拟系谱只有一代，全部个体为 founder 且全部有基因型；A/H 结果仅作为简单流程对照，不能代表多代系谱或部分个体有基因型时的扩展性能。
- Part 4 当前只报告 t1。
- 正式公开前还需要由作者和团队确定开源许可证。

师兄交接建议按以下顺序演示：运行 `examples/quickstart.py`，查看矩阵与 ID 文件，说明 H 的 ID 对齐和正则化参数，打开 `results/` 核对论文表格，再依次阅读 `benchmarks/simulation/README.md` 和 `benchmarks/rss/README.md` 了解完整性能复现入口。
