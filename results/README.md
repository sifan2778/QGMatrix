# Result map

- `part1_accuracy/matrix_consistency.csv`: HPmatrix versus AGHmatrix after explicit two-way ID alignment on the Cleveland et al. public pig dataset.
- `part1_accuracy/inverse_solver_validation.csv`: structured H inverse and Jacobi-PCG algebraic checks.
- `part3_performance/rss_benchmark_long.csv`: 80 process-level measurements from ten simulated datasets, four matrices, and two software workflows.
- `part3_performance/rss_benchmark_comparison.csv`: paired time and peak-RSS ratios derived from the long table.
- `part3_performance/figure1_individual_scaling.png`: individual-count scaling at 20,000 SNPs.
- `part3_performance/figure2_marker_scaling.png`: marker-count scaling for G and D_G at 5,000 individuals.
- `part4_application/blupf90_ebv_comparison.csv`: t1 EBV agreement after matrices from both workflows were passed to the same BLUPF90+ model.

The repository does not contain the 52,843-SNP public genotype matrix, simulated PLINK datasets, generated dense matrices, or BLUPF90+ executables. Their size or redistribution terms make them unsuitable for source control. `docs/REPRODUCIBILITY.md` identifies the data and records the analysis boundary.
