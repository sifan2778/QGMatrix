# Repeated process-level RSS benchmark

This folder contains the scripts used for the manuscript Part 3 comparison. Each HPmatrix/AGHmatrix × A/G/D_G/H × simulated-design combination runs in a separate process three times. The eight cases within each design and repeat are shuffled using a recorded deterministic seed. GNU `/usr/bin/time -v` records wall-clock time and maximum resident set size.

## Generate the simulated inputs

The exact ten-design generator is in `benchmarks/simulation/`. It uses simer 1.0.0, a fixed configuration order, and a deterministic seed. See `benchmarks/simulation/README.md` before running the RSS benchmark.

## Required external data layout

`HP_BENCH_DATA` must contain one directory per label. Each label contains exactly one directory whose name includes `Simer_Data_plink`, followed by `replication1/<label>.bed`, `.bim`, `.fam`, and `.ped`.

AGHmatrix G and D_G use pre-generated genotype CSV files named `<label>_geno.csv`. Set `HP_AGH_INPUTS` to that directory. This preserves the native end-to-end workflow used in the paper and must be disclosed when interpreting memory results.

## HPC4 submission

From the repository root on HOM03:

```bash
export HP_BENCH_DATA="$HOME/HET01/path/to/benchmark_data"
export HP_AGH_INPUTS="$HOME/HET01/path/to/aghmatrix_csv_inputs"
export HP_BENCH_RESULTS="$HOME/HET01/path/to/repeated_results"
sbatch benchmarks/rss/run_rss_repeated.sbatch
```

The Slurm array contains 30 tasks: ten designs × three repeats. Array concurrency is one. For a one-task pilot:

```bash
sbatch --array=0 benchmarks/rss/run_rss_repeated.sbatch
```

After the array finishes, combine the 240 process measurements:

```bash
srun --partition=het01 --cpus-per-task=1 --mem=2G --time=00:10:00   bash -lc 'source /opt/Modules/current/init/bash; module purge; module load ifblup;   python benchmarks/rss/combine_rss_repeated.py "$HP_BENCH_RESULTS/full_<array_job_id>"'
```

The worker writes a manifest, environment versions, randomized case order, stdout/stderr, GNU time records, and `rss_summary.tsv` for each task. The combiner produces the long table, per-software summary statistics, paired median ratios, and a Markdown report. A time or RSS ratio above one means HPmatrix is faster or uses less peak resident memory, respectively.

The published run used one CPU and 64 GiB per task on HET01, with OpenBLAS, OMP, MKL, and BLIS threads fixed to one. Python was 3.12.12 with NumPy 2.3.5, pandas 2.3.3, and SciPy 1.16.3; R was 4.5.3 with AGHmatrix 3.0.1.

## Regenerate the manuscript figures

```bash
python benchmarks/rss/plot_repeated_results.py \
  results/part3_performance/rss_benchmark_summary.csv \
  results/part3_performance
```

The plotting dependency is listed in `requirements-dev.txt`. Points are three-run medians and error bars are minimum–maximum ranges.
