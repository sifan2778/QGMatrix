# Simulated benchmark data

`generate_benchmark_data.R` recreates the ten Part 3 designs with simer 1.0.0 and a single deterministic random-number stream seeded at 2026. The fixed row order in `simulation_manifest.tsv` is part of the design: five individual-scaling datasets are generated first, followed by five marker-scaling datasets.

On HPC4, choose a writable HET01 directory and submit the generator from the repository root:

```bash
export HP_BENCH_DATA="$HOME/HET01/path/to/benchmark_data"
sbatch benchmarks/simulation/generate_benchmark_data.sbatch
```

The generator uses one generation (`SP$reprod$pop.gen = 1`), so every pedigree record is a founder and every simulated individual is genotyped. Therefore the Part 3 A and H runs are simple workflow controls; they do not represent a multigeneration pedigree or an H matrix with ungenotyped animals. The G and D_G marker-scaling designs are the primary scalability evidence.

The large PLINK outputs are intentionally excluded from Git. The generator writes `simulation_manifest.tsv` with dataset sizes, generation order, seed, and R/simer versions. Keep that manifest with the generated data.
