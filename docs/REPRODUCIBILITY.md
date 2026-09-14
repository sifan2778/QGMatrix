# Reproducibility guide

## Evidence layers

The paper uses four separate checks. Part 1 compares seven matrices with AGHmatrix after matching row and column IDs. Part 2 documents the supported matrix and export workflow. Part 3 measures elapsed time and peak resident memory on simulated data. Part 4 sends A, G, and H from each implementation into the same BLUPF90+ model and compares t1 EBVs.

## Public real data

Accuracy and application tests use FileS1 from Cleveland MA, Hickey JM, and Forni S, *A Common Dataset for Genomic Analysis of Livestock Populations*, G3 (2012), DOI `10.1534/g3.111.001453`. The analysis contains 6,473 pedigree individuals, 3,534 genotyped individuals, 52,843 SNPs, and five phenotypes. The public data must be obtained from the article supplement; it is not duplicated here.

The matrix-comparison workflow must:

1. Preserve the original continuous 0–2 dosages.
2. Treat all IDs as strings.
3. Reorder both rows and columns by the common ID list before comparing matrices.
4. Record the matrix definition, allele-frequency rule, diagonal regularization, tau, and omega.
5. Report Pearson correlation, maximum absolute error, and Frobenius difference.

## Inverse and solver checks

For a matrix K and reported inverse K_inv, calculate the residual against the matrix that was actually inverted, including any declared diagonal ridge. Report the maximum absolute element, Frobenius norm, and elementwise RMS of `K @ K_inv - I`. For CG or PCG, recompute the true residual using the original operator after the solver returns.

The reported H test used tau=1, omega=1, and a 1e-4 ridge on G22. The structured inverse was also compared with a direct dense inverse under the same definition.

## Unified Part 3 benchmark

The simulated PLINK inputs are regenerated with `benchmarks/simulation/generate_benchmark_data.R`. The script requires simer 1.0.0 and uses a single deterministic random-number stream seeded at 2026; its fixed ten-dataset generation order is recorded in the generated manifest. The large PLINK files are not stored in Git.

The simulator uses one generation, so all pedigree entries are founders, and every simulated individual is genotyped. This makes A an identity-like control and removes the ungenotyped block from H. A/H timings should be interpreted as simple workflow controls; they do not establish performance for deep pedigrees or partially genotyped populations. G and D_G provide the principal scaling comparison.

The ten designs are:

- 20,000 SNPs with 1,000, 3,000, 5,000, 8,000, or 10,000 individuals.
- 5,000 individuals with 5,000, 10,000, 20,000, 50,000, or 100,000 SNPs.

Each software/design/matrix combination runs in a separate process three times, giving 240 measurements. The eight software × matrix cases within each design and repeat are shuffled with a recorded deterministic seed. GNU `/usr/bin/time -v` records wall-clock time and maximum RSS. Each Slurm task requests one CPU and 64 GiB; numerical-library thread variables and array concurrency are both set to one. Primary estimates are medians, accompanied by minimum–maximum ranges, means, and standard deviations. The published run used Python 3.12.12, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3, R 4.5.3, and AGHmatrix 3.0.1.

This is an end-to-end native-workflow comparison. HPmatrix reads PLINK BED blocks for G and D_G; the AGHmatrix workflow loads a prepared genotype CSV. H uses numerically identical A and G values, serialized as NPY for HPmatrix and CSV for R. Input parsing and serialization are therefore part of the measured result. The results support workflow-level scalability claims and do not isolate a common in-memory matrix kernel.

## Part 4 application check

A, G, and H from each workflow are converted to BLUPF90+ user-matrix files and analyzed with the same phenotype records, animal ordering, variance components, and random-animal model. Only the matrix source changes. The reported comparison uses dense operations after the sparse-hash route failed for the large user matrices. EBV correlation establishes interoperability and numerical agreement; it is not an external prediction-accuracy estimate.

## Commands

Run the deterministic core checks:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python examples/quickstart.py
```

For the full RSS workflow, first generate the simulated inputs as described in `benchmarks/simulation/README.md`, then follow `benchmarks/rss/README.md`. Regenerate the two performance figures with `benchmarks/rss/plot_repeated_results.py`. Keep raw data and generated matrices outside Git and retain the generated manifests with them.
