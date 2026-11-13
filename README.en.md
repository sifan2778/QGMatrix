# Quantitative Genetics Matrix Toolkit (qgmatrix)

English | [简体中文](README.md)

qgmatrix is a relationship-matrix toolkit for quantitative genetics. It builds seven relationship matrices from pedigree and genotype data, computes exact dense matrix inverses, and solves linear systems with CG/PCG. All computation runs on the CPU; numerical kernels call the BLAS/LAPACK backend linked into NumPy/SciPy.

## Feature Overview

| Matrix / feature | Input | Method | Output size |
|---|---|---|---|
| A: pedigree additive relationship | 3-column pedigree (ID, sire, dam) | Tabular method with inbreeding recursion | n_ped × n_ped |
| D_A: pedigree dominance | pedigree | dominance approximation from parental additive relationships | n_ped × n_ped |
| G: genomic additive | PLINK BED/BIM/FAM | VanRaden Method 1 | n_geno × n_geno |
| D_G: genomic dominance | PLINK or genotype CSV | Vitezica dominance coding | n_geno × n_geno |
| E: additive × additive epistasis | G | elementwise product `G * G` | same as G |
| H: single-step additive | A, G and their IDs | Martini block formula | same as A |
| H_D: single-step dominance | D_A, D_G and their IDs | same block builder as H | same as D_A |
| A⁻¹ | pedigree | Henderson's direct construction | n_ped × n_ped |
| D_A⁻¹ | pedigree | full-sib class compression or Cholesky | n_ped × n_ped |
| G⁻¹ | PLINK | Cholesky or Woodbury | n_geno × n_geno |
| D_G⁻¹ | PLINK or CSV | Cholesky or Woodbury | n_geno × n_geno |
| H⁻¹ / H_D⁻¹ | component matrices and optional component inverses | direct block-precision assembly | same as pedigree component |
| Inverse of any saved matrix | CSV/NPY/NPZ matrix | Cholesky (optional pseudo-inverse) | same as input |
| CG / PCG | `matvec(v)`, right-hand side b | conjugate gradient / preconditioned CG | solution vector x |

Notes:

- `n_ped` includes missing parents completed by the program.
- The D_A definition ignores the full effect of inbreeding on dominance relationships and should not be treated as an exact dominance covariance for arbitrarily inbred populations.
- CG/PCG solve `Kx = b` without forming `K⁻¹`. Use them when only a solution vector is needed; export a full inverse only when a downstream step explicitly requires one.
- All matrices are dense float64 in memory. G/D_G read SNPs in blocks but still hold the full n×n matrix at the end.

## Installation

Python 3.10 or newer is required. The core install does not pull in a PLINK reader; install the `plink` extra when building G/D_G:

```bash
# install from the repository
python -m pip install .

# development install with PLINK support
python -m pip install -e ".[plink,test]"
```

| Purpose | Dependencies |
|---|---|
| Inversion and solvers (`qgmatrix.linalg`) | NumPy, SciPy |
| Pedigree matrices, I/O, unified CLI | plus pandas (included in the core install) |
| PLINK-backed G/D_G | plus `pysnptools` (`plink` extra) |

After installation, run `qgmatrix --help` (equivalently `python -m qgmatrix --help`).

## Input Formats

### Pedigree

The first three columns are `ID Sire Dam`, whitespace- or comma-separated, without a header. Unknown parents are coded `0`. IDs are handled as strings; do not use `0` as a real individual ID:

```text
1 0 0
2 0 0
3 1 2
4 1 2
```

The program completes parents that are absent from the ID column and sorts individuals by generation and ID, so the output order may differ from the input file. Associate downstream phenotypes through the output IDs, not input row numbers.

Note: SIMER `.ped` files may carry an `index sir dam` header; remove it in a copy before use. This pedigree file is also not the same format as a PLINK text `.ped` with genotypes.

### Genotypes

A PLINK binary triplet, passed by prefix (without extension):

```text
data/geno.bed
data/geno.bim
data/geno.fam
```

- Dosages are read as 0/1/2, missing as NaN; the FAM IID is the output ID and must be unique across families.
- Dosages must be `0/1/2/missing`; fully missing markers are excluded, and data with no polymorphic information raises an error.
- Marker quality control (MAF, call rate, HWE, and so on) belongs upstream.
- D_G also accepts CSV: first column ID, remaining columns dosages, an optional header row. Text IDs such as `001` or `NA` are preserved verbatim.

### Output Formats

| Format | Files | Use |
|---|---|---|
| CSV | `A.csv` (row IDs in the first column, column IDs in the header) | inspecting small matrices, text interoperability |
| NPY | `A.npy` + `A_ids.npy` | numeric exchange |
| NPZ | `A.npz` | archiving and reuse (recommended default) |

An NPZ file stores the matrix, IDs, and metadata (matrix kind, build parameters, source fingerprints, inverse diagnostics) in one file and is verified on load. CSV/NPY carry no metadata. All three formats validate matrix/ID consistency when read.

## Command Line

The examples assume pedigree `data/pedigree.txt` and PLINK prefix `data/geno`. Single-matrix commands do not create output directories.

### Building single matrices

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

### Building dedicated inverses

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

The optional component-inverse files of `build_H_inverse`/`build_HD_inverse` may be omitted; missing components are then computed with strict Cholesky. When provided, they must correspond to the input matrices (verified by source fingerprints); pass `--trust-provided-inverses` only for legacy products or raw arrays whose provenance you have confirmed yourself.

### Building everything in one run

```bash
qgmatrix run_all \
  --pedigree data/pedigree.txt \
  --bfile data/geno \
  --out_prefix output/matrix \
  --output-format npz \
  --bending 0.01 --dg-bending 0 \
  --tau 1.0 --omega 1.0
```

Outputs are `matrix_A.npz`, `matrix_DA.npz`, `matrix_G.npz`, `matrix_DG.npz`, `matrix_E.npz`, `matrix_H.npz`, `matrix_HD.npz`. `--output-format` accepts `csv`, `npy`, or `npz`.

`run_smart` detects input types by extension:

```bash
qgmatrix run_smart --input data/pedigree.txt data/geno.bed \
  --out_prefix output/matrix --output-format npz
```

When you know the input types, prefer `run_all` or the single-matrix commands.

### Inverting any saved matrix

```bash
qgmatrix invert \
  --matrix output/A.npz \
  --out output/A_inverse.npz \
  --lambda_reg 0 --fallback raise --max-residual 1e-8
```

List all options with `qgmatrix --help`, or `qgmatrix build_H --help`.

## Python API

### Build, save, invert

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

# invert a saved matrix
A_loaded = load_relationship_matrix("output/A.npz")
A_inv = A_loaded.inverse(output_path="output/A_inverse.npz")
print(A_inv.diagnostics.method, A_inv.diagnostics.residual_max)
```

Builder functions return `RelationshipMatrix` objects carrying `matrix`, `ids`, `kind`, `metadata`, and diagnostics; `save()` writes CSV/NPY/NPZ and `as_tuple()` returns the legacy `(matrix, ids)` pair.

Lower-level functions (`qgmatrix.pedigree`, `qgmatrix.genomic`, and the `build_all_matrices` compatibility layer) return `(matrix, ids)` pairs, which suits embedding into existing scripts.

### Building G⁻¹ directly from PLINK

A saved G no longer carries the genotype factor, so it can only go through generic dense inversion. Building from the PLINK prefix enables the Woodbury route:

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

With `Z` the centered genotype matrix, `s = sum(2p(1-p))`, and total ridge `δ = bending_val + lambda_reg`, the inversion target and the Woodbury form are:

$$
G_\delta=\frac{ZZ^\mathsf T}{s}+\delta I_n,
\qquad
G_\delta^{-1}=\frac{1}{\delta}\left[I_n-Z\left(Z^\mathsf TZ+s\delta I_q\right)^{-1}Z^\mathsf T\right].
$$

Method selection (`auto`): with `δ = 0` no exact inverse exists (the sample-centered G is singular) and the call raises; with `δ > 0` and `2q < n`, Woodbury is selected, otherwise Cholesky. Cholesky costs O(n³); Woodbury costs O(n²q + nq² + q³), where q is the number of nonzero centered marker columns.

### Solving linear systems with CG / PCG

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

Both solvers require a symmetric positive-definite operator. They return `(x, iterations, relative residual)`; verify the true residual independently afterwards.

## Main Parameters

| Parameter | Default | Effect |
|---|---|---|
| `bending_val` / `--bending` | 0.01 for G, 0 for D_G | diagonal ridge `bending × I` added after construction |
| `lambda_reg` / `--lambda-reg` | 0 | additional ridge at inversion time; adds to bending for the total ridge |
| `inverse_method` / `--method` | `auto` | `auto`/`cholesky`/`woodbury` (`full_sib` additionally for D_A⁻¹) |
| `tau` / `--tau` | 1.0 | weight of the genomic block inverse in H/H_D |
| `omega` / `--omega` | 1.0 | weight of the pedigree block inverse in H/H_D |
| `max_residual` / `--max-residual` | 1e-8 | inverse quality gate (both the max identity-residual element and `Frobenius/sqrt(n)`) |
| `fallback` / `--fallback` | `raise` | behavior on Cholesky failure; `pinv` explicitly requests a Moore–Penrose inverse |
| `block_size` / `--block-size` | 2048 | SNPs read per block for G/D_G |
| `--use_float32` | off | float32 working matrices for H/H_D |
| `--output-format` | `csv` | pipeline-wide output format |

Numerical note: `max_residual` is a quality gate, not a tolerance knob. An ill-conditioned matrix can pass factorization yet fail the residual gate; in that case inspect data quality and conditioning first, consider adding ridge, and relax the threshold only after reviewing the diagnostics. float32 inputs generally need a looser threshold — determine it from the returned residual diagnostics.

## Performance and Memory

- One n×n float64 matrix occupies about `8·n²` bytes: 10,000² is roughly 0.8 GB, 30,000² about 7.2 GB. Peak usage is higher because inputs, factorizations, inverses, and temporaries coexist.
- A dense inverse has n² output values and cannot go below that bound. When only `K⁻¹b` is needed, use `pcg_solve` with a `matvec` instead of forming the full inverse.
- BLAS-bound stages (G/D_G construction, Cholesky) scale with thread count; control them through `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS`. On multi-socket aarch64 servers, sweep the thread count first with `benchmark/thread_sweep.py`.
- Before running matrices with n ≥ 2×10⁴ on ARM servers, check transparent hugepages: `cat /sys/kernel/mm/transparent_hugepage/enabled`, expecting `[always]`. With the default `madvise`, stride-heavy stages are markedly slower; if you have permission, enable it temporarily and restore it after the job (see `docs/performance-2026-11.md`).

### Optional native kernels

Four serial hotspots — the pedigree recursion, Henderson A⁻¹ assembly, the `TDT'` operator, and the full-sib expansion — ship as optional C kernels. Without them, the equivalent NumPy implementations are used automatically; installation and everyday use do not depend on them. Compile in place on the target machine; the same source builds on x86-64 and aarch64:

```bash
bash scripts/build_native.sh
python -c "from qgmatrix import _accel; print(_accel.native_status())"
```

The distributed wheel stays pure Python; the C kernels are never part of a release.

## Running on an HPC Cluster

Using HPC4 as the example (submit Slurm jobs through the HOM03 login node). Save the template as `smoke.sbatch` and adjust partition, cores, memory, and time limit as needed:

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

Submit and monitor:

```bash
sbatch smoke.sbatch
squeue -u "$USER"
sacct -X -j <jobid> -o JobID,State,Elapsed,ExitCode
```

Logs are written to `slurm-<name>-<jobid>.out/.err` in the submission directory. Reinitialize Modules inside every job; do not run long computations in the login shell.

## Repository Layout

```text
qgmatrix/            main package (builders, inverses, I/O, CLI, provenance)
├── api.py           labelled high-level API (RelationshipMatrix)
├── pedigree.py      pedigree loading and A/D_A
├── genomic.py       G/D_G/E and marker statistics
├── additive_inverse.py / pedigree_inverse.py   A⁻¹, D_A⁻¹
├── genomic_inverse.py / dominance_inverse.py   G⁻¹, D_G⁻¹
├── single_step.py / single_step_inverse.py     H, H_D and their inverses
├── linalg.py        generic inversion, CG/PCG, residual metrics
├── io.py            CSV/NPY/NPZ I/O
├── cli.py           command-line entry point
├── _accel.py        optional native-kernel loader
└── _native/         C kernel sources
benchmark/           benchmark scripts
tests/               test suite
build_all_matrices.py / matrix_inverse.py   legacy script entry points
docs/                supplementary documentation
```
