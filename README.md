# HPmatrix

HPmatrix is a Python workflow for constructing, checking, inverting, and exporting relationship matrices used in genetic evaluation. The paper reproducibility snapshot covers seven matrices: pedigree additive A, genomic additive G, pedigree dominance D_A, genomic dominance D_G, additive-by-additive epistasis E, single-step additive H, and single-step dominance H_D.

This private repository is the team-review version associated with the planned Software and Workflow Report. Large genotype files, generated dense matrices, and BLUPF90+ executables are intentionally excluded.

[中文交接说明](README.zh-CN.md) | [Reproducibility guide](docs/REPRODUCIBILITY.md) | [Result tables](results/README.md)

## What is included

| Component | Definition or role | Output population |
|---|---|---|
| A | Tabular pedigree recursion | Full pedigree |
| G | VanRaden method 1 | Genotyped individuals |
| D_A | Pedigree dominance relationship | Full pedigree |
| D_G | Vitezica orthogonal dominance coding | Genotyped individuals |
| E | Hadamard product G ⊙ G | Genotyped individuals |
| H | Single-step integration of A and G | Full pedigree |
| H_D | Single-step integration of D_A and D_G | Full pedigree |
| Inversion | Cholesky with explicit optional pseudoinverse | Same as input |
| Linear solve | CG and Jacobi-PCG with true-residual checks | One solution vector |

D_E or a DE matrix is not implemented or claimed in this release.

## Installation

Python 3.12.12, NumPy 2.3.5, pandas 2.3.3, and SciPy 1.16.3 were used for the reported experiments. Install into an existing isolated environment:

```bash
python -m pip install -r requirements.txt
```

`pysnptools` is needed for PLINK BED/BIM/FAM input. The pedigree-only example and regression tests require NumPy, pandas, and SciPy.

## Five-minute check

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python examples/quickstart.py
```

The example accepts a four-individual pedigree with a header, builds A and D_A, saves matrix values together with IDs, and verifies the inverse of A.

## Command-line workflow

Pedigree input uses the first three columns as `ID Sire Dam`. It may be whitespace- or comma-separated and may contain a recognized header. Unknown parents use `0`; IDs are treated as strings.

```bash
# Pedigree matrices
python build_all_matrices.py build_A --pedigree pedigree.txt --out output/A.npy
python build_all_matrices.py build_DA --pedigree pedigree.txt --out output/DA.npy

# PLINK matrices; pass a prefix without .bed/.bim/.fam
python build_all_matrices.py build_G --bfile geno --bending 0.01 --out output/G.npy
python build_all_matrices.py build_D --bfile geno --out output/DG.npy

# Derived and single-step matrices
python build_all_matrices.py build_E --gmatrix output/G.npy --out output/E.npy
python build_all_matrices.py build_H --amatrix output/A.npy --gmatrix output/G.npy   --tau 1 --omega 1 --lambda-reg 1e-4 --out output/H.npy
python build_all_matrices.py build_HD --damatrix output/DA.npy --dgmatrix output/DG.npy   --tau 1 --omega 1 --lambda-reg 1e-4 --out output/HD.npy
```

NPY output is accompanied by `<name>_ids.npy`. Keep the pair together. CSV output stores row and column labels and is intended mainly for inspection and software exchange.

Python users can import the public functions directly from `build_all_matrices.py` and `matrix_inverse.py`. The latter provides `safe_inv_spd`, `cg_solve`, `pcg_solve`, `jacobi_precond_from_diag`, and residual utilities. `safe_inv_spd` raises when Cholesky fails unless `allow_pinv=True` is requested explicitly.

## Validation summary

Accuracy used the public Cleveland et al. pig dataset: 6,473 pedigree individuals, 3,534 genotyped individuals, and 52,843 SNPs. After explicit ID alignment, the seven matrix correlations with AGHmatrix ranged from 0.9999647 to 1.0000000. The structured H inverse had a Frobenius identity residual of 4.79e-9 and differed from the direct dense inverse by 3.49e-12 in relative Frobenius norm. Jacobi-PCG achieved a mean true relative residual of 9.20e-8.

The simulated PLINK inputs can be regenerated with the fixed-seed workflow in `benchmarks/simulation/`. The unified end-to-end benchmark used ten simulated designs, three independent runs per combination, randomized case order, and process-level GNU `/usr/bin/time -v` measurements. Median comparisons under the tested native workflows showed:

- G was 1.40–2.71 times faster and used 2.39–33.83 times less peak RSS in HPmatrix.
- D_G was 1.23–1.93 times faster and used 2.05–30.34 times less peak RSS in HPmatrix.
- A was 1.66–2.63 times faster in AGHmatrix; its memory direction varied with scale.
- H was 1.88–2.80 times faster in AGHmatrix; peak RSS was similar, with AGHmatrix/HPmatrix ratios of 0.88–1.14.

![Individual scaling](results/part3_performance/figure1_individual_scaling.png)

![Marker scaling](results/part3_performance/figure2_marker_scaling.png)

The simulated pedigrees contain one founder generation and all simulated individuals are genotyped. A/H timings are therefore simple workflow controls rather than evidence for multigeneration or partially genotyped populations. HPmatrix reads PLINK BED blocks for G and D_G, whereas the AGHmatrix benchmark loads a prepared genotype CSV. These results compare complete user workflows, including input loading; they do not isolate a common in-memory kernel.

For the downstream t1 analysis, EBV Pearson correlations after passing matrices to the same BLUPF90+ model were 1.000000 for A, 0.999938 for G, and 0.999930 for H. This demonstrates interoperability and numerical agreement, not external prediction accuracy.

## Repository map

```text
build_all_matrices.py           validated seven-matrix builder and CLI
matrix_inverse.py               direct inverse, CG/PCG, and residual checks
examples/                       deterministic pedigree example
tests/                          core regression tests
benchmarks/simulation/          deterministic simer input generator
benchmarks/rss/                 unified process-level benchmark and plotting scripts
results/                        compact manuscript tables and figures
docs/REPRODUCIBILITY.md         data, definitions, and reproduction boundary
environment-hpc4.txt            tested software versions
```

## Numerical and scope limits

- Dense n by n matrices still require O(n²) memory even when SNPs are read in blocks.
- D_A uses the currently validated non-inbred parameterization and should not be generalized to arbitrary inbred populations without further work.
- H and H_D require explicit, unique IDs; only individuals present in both component matrices enter the genotyped block.
- A ridge changes the matrix definition. Record `bending`, `lambda_reg`, tau, and omega with every result.
- Part 3 uses three runs per combination on one HET01 node; cross-node replication and common in-memory kernel comparisons remain future work.
- Only phenotype t1 is included in the current BLUPF90+ comparison.

## Data, citation, and licensing

The real-data tests use FileS1 from Cleveland MA, Hickey JM, and Forni S, *A Common Dataset for Genomic Analysis of Livestock Populations*, G3 (2012), DOI `10.1534/g3.111.001453`. Obtain the supplement from the article source and follow its terms.

Citation metadata is provided in `CITATION.cff`. No open-source license has been selected yet, so the repository should remain private during team review and should not be redistributed outside the authorized collaborators. Choose a license before public journal release.
