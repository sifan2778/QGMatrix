#!/usr/bin/env bash
#SBATCH --job-name=hpmatrix-rss
#SBATCH --partition=het01
#SBATCH --array=0-9%1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail
: "${HP_BENCH_DATA:?set HP_BENCH_DATA to the simulated-data root}"
: "${HP_AGH_INPUTS:?set HP_AGH_INPUTS to the AGHmatrix genotype-CSV directory}"
: "${HP_BENCH_RESULTS:?set HP_BENCH_RESULTS to a server result directory}"
source /opt/Modules/current/init/bash
export LC_ALL=C
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1

labels=(
  ind_stress_N1k_M20k ind_stress_N3k_M20k ind_stress_N5k_M20k
  ind_stress_N8k_M20k ind_stress_N10k_M20k snp_stress_N5k_M5k
  snp_stress_N5k_M10k snp_stress_N5k_M20k snp_stress_N5k_M50k
  snp_stress_N5k_M100k
)
label="${labels[$SLURM_ARRAY_TASK_ID]}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
script_dir="$repo_root/benchmarks/rss"
batch_root="$HP_BENCH_RESULTS/full_${SLURM_ARRAY_JOB_ID}"
out_dir="$batch_root/${SLURM_ARRAY_TASK_ID}_${label}"
prepared_dir="$HP_BENCH_RESULTS/prepared"
mkdir -p "$out_dir" "$prepared_dir"

{
  echo "job_id=$SLURM_JOB_ID"
  echo "array_job_id=$SLURM_ARRAY_JOB_ID"
  echo "array_task_id=$SLURM_ARRAY_TASK_ID"
  echo "node=$(hostname -s)"
  echo "started=$(date -Is)"
  echo "partition=$SLURM_JOB_PARTITION"
  echo "cpus=$SLURM_CPUS_PER_TASK"
  echo "requested_memory=$SLURM_MEM_PER_NODE"
  echo "threads=1"
  echo "label=$label"
  echo "repository=$repo_root"
} > "$out_dir/manifest.txt"

module purge
module load ifblup
python -c 'import sys,numpy,pandas,scipy,pysnptools; print("python",sys.version.replace("\n"," ")); print("numpy",numpy.__version__); print("pandas",pandas.__version__); print("scipy",scipy.__version__)' >> "$out_dir/versions.txt"
python "$script_dir/prepare_h_inputs.py" --label "$label" --code-dir "$repo_root" \
  --data-base "$HP_BENCH_DATA" --prepared-dir "$prepared_dir" \
  > "$out_dir/prepare.out" 2> "$out_dir/prepare.err"
module purge
module load env/r-breeding/4.5
Rscript --vanilla -e 'cat("R ",R.version.string,"\nAGHmatrix ",as.character(packageVersion("AGHmatrix")),"\n",sep="")' >> "$out_dir/versions.txt"

printf 'software\tmatrix\tlabel\tstatus\tmax_rss_kb\telapsed_external\tuser_s\tsystem_s\n' > "$out_dir/rss_summary.tsv"
run_case() {
  local software="$1" matrix="$2"; shift 2
  local stem="${software}_${matrix}" status=0
  set +e
  /usr/bin/time -v -o "$out_dir/${stem}.time" "$@" > "$out_dir/${stem}.out" 2> "$out_dir/${stem}.err"
  status=$?
  set -e
  local maxrss elapsed user_s system_s
  maxrss=$(awk -F': ' '/Maximum resident set size/{print $2}' "$out_dir/${stem}.time")
  elapsed=$(awk -F': ' '/Elapsed \(wall clock\) time/{print $2}' "$out_dir/${stem}.time")
  user_s=$(awk -F': ' '/User time \(seconds\)/{print $2}' "$out_dir/${stem}.time")
  system_s=$(awk -F': ' '/System time \(seconds\)/{print $2}' "$out_dir/${stem}.time")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$software" "$matrix" "$label" "$status" "$maxrss" "$elapsed" "$user_s" "$system_s" >> "$out_dir/rss_summary.tsv"
  [[ "$status" -eq 0 ]]
}

for matrix in A G DG H; do
  module purge; module load ifblup
  run_case HPmatrix "$matrix" python "$script_dir/rss_hp_worker.py" \
    --matrix "$matrix" --label "$label" --code-dir "$repo_root" \
    --data-base "$HP_BENCH_DATA" --prepared-dir "$prepared_dir"
  module purge; module load env/r-breeding/4.5
  run_case AGHmatrix "$matrix" Rscript --vanilla "$script_dir/rss_r_worker.R" \
    --matrix "$matrix" --label "$label" --data-base "$HP_BENCH_DATA" \
    --legacy-results "$HP_AGH_INPUTS" --prepared-dir "$prepared_dir"
done

echo "finished=$(date -Is)" >> "$out_dir/manifest.txt"
cat "$out_dir/rss_summary.tsv"
