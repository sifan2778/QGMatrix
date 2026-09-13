# Unified process-level RSS benchmark

This folder contains the scripts used for the manuscript Part 3 comparison. The benchmark measures each software and matrix combination in a separate process with GNU `/usr/bin/time -v`. It covers A, G, D_G, and H over ten simulated designs.

## Required external data layout

`HP_BENCH_DATA` must contain one directory per label. Each label contains exactly one directory whose name includes `Simer_Data_plink`, followed by `replication1/<label>.bed`, `.bim`, `.fam`, and `.ped`.

AGHmatrix G and D_G use pre-generated genotype CSV files named `<label>_geno.csv`. Set `HP_AGH_INPUTS` to that directory. This preserves the native end-to-end workflow used in the paper and must be disclosed when interpreting memory results.

## HPC4 submission

From the repository root on HOM03:

```bash
export HP_BENCH_DATA="$HOME/HET01/path/to/benchmark_data"
export HP_AGH_INPUTS="$HOME/HET01/path/to/aghmatrix_csv_inputs"
export HP_BENCH_RESULTS="$HOME/HET01/path/to/results"
sbatch benchmarks/rss/run_rss_array.sbatch
```

For a single pilot corresponding to the 5,000-individual, 20,000-SNP design:

```bash
sbatch --array=7 benchmarks/rss/run_rss_array.sbatch
```

After all ten tasks finish, load the Python module in a small Slurm allocation and combine the task summaries:

```bash
srun --partition=het01 --cpus-per-task=1 --mem=2G --time=00:10:00   bash -lc 'source /opt/Modules/current/init/bash; module purge; module load ifblup;   python benchmarks/rss/combine_rss_array.py "$HP_BENCH_RESULTS/full_<array_job_id>"'
```

The submitted script writes a manifest, environment versions, stdout/stderr, GNU time records, and `rss_summary.tsv` for each task. `time_speedup_agh_over_hp > 1` means HPmatrix is faster. `rss_ratio_agh_over_hp > 1` means HPmatrix uses less peak resident memory.
