#!/usr/bin/env bash
#SBATCH --job-name=hpmatrix-rss-r3
#SBATCH --partition=het01
#SBATCH --array=0-29%1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err

set -euo pipefail
export LC_ALL=C
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
source /opt/Modules/current/init/bash

labels=(
  ind_stress_N1k_M20k
  ind_stress_N3k_M20k
  ind_stress_N5k_M20k
  ind_stress_N8k_M20k
  ind_stress_N10k_M20k
  snp_stress_N5k_M5k
  snp_stress_N5k_M10k
  snp_stress_N5k_M20k
  snp_stress_N5k_M50k
  snp_stress_N5k_M100k
)
label_index=$((SLURM_ARRAY_TASK_ID % 10))
repeat=$((SLURM_ARRAY_TASK_ID / 10 + 1))
label="${labels[$label_index]}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
code_dir="${HP_CODE_DIR:-$repo_root}"
data_base="${HP_BENCH_DATA:?Set HP_BENCH_DATA to the simulated-data root}"
legacy_results="${HP_AGH_INPUTS:?Set HP_AGH_INPUTS to the AGHmatrix CSV directory}"
results_root="${HP_BENCH_RESULTS:?Set HP_BENCH_RESULTS to an output directory}"
script_dir="$repo_root/benchmarks/rss"
batch_root="$results_root/full_${SLURM_ARRAY_JOB_ID}"
out_dir="$batch_root/${SLURM_ARRAY_TASK_ID}_${label}_rep${repeat}"
prepared_dir="${HP_PREPARED_INPUTS:-$results_root/prepared}"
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
  echo "repeat=$repeat"
  echo "random_seed=$((20260913 + SLURM_ARRAY_TASK_ID))"
} > "$out_dir/manifest.txt"

module purge
module load ifblup
python -c 'import sys,numpy,pandas,scipy,pysnptools; print("python",sys.version.replace("\n"," ")); print("numpy",numpy.__version__); print("pandas",pandas.__version__); print("scipy",scipy.__version__)' >> "$out_dir/versions.txt"
python "$script_dir/prepare_h_inputs.py"   --label "$label" --code-dir "$code_dir" --data-base "$data_base"   --prepared-dir "$prepared_dir"   > "$out_dir/prepare.out" 2> "$out_dir/prepare.err"

mapfile -t cases < <(
  python -c 'import random,sys; x=["HPmatrix:A","HPmatrix:G","HPmatrix:DG","HPmatrix:H","AGHmatrix:A","AGHmatrix:G","AGHmatrix:DG","AGHmatrix:H"]; random.Random(int(sys.argv[1])).shuffle(x); print(*x,sep="\n")'     "$((20260913 + SLURM_ARRAY_TASK_ID))"
)
printf '%s\n' "${cases[@]}" > "$out_dir/run_order.txt"

module purge
module load env/r-breeding/4.5
Rscript --vanilla -e 'cat("R ",R.version.string,"\nAGHmatrix ",as.character(packageVersion("AGHmatrix")),"\n",sep="")' >> "$out_dir/versions.txt"

printf 'software\tmatrix\tlabel\trepeat\trun_order\tstatus\tmax_rss_kb\telapsed_external\tuser_s\tsystem_s\n' > "$out_dir/rss_summary.tsv"

run_case() {
  local software="$1"
  local matrix="$2"
  local run_order="$3"
  shift 3
  local stem
  stem="$(printf '%02d' "$run_order")_${software}_${matrix}"
  local status=0
  set +e
  /usr/bin/time -v -o "$out_dir/${stem}.time" "$@" > "$out_dir/${stem}.out" 2> "$out_dir/${stem}.err"
  status=$?
  set -e
  local maxrss elapsed user_s system_s
  maxrss=$(awk -F': ' '/Maximum resident set size/{print $2}' "$out_dir/${stem}.time")
  elapsed=$(awk -F': ' '/Elapsed \(wall clock\) time/{print $2}' "$out_dir/${stem}.time")
  user_s=$(awk -F': ' '/User time \(seconds\)/{print $2}' "$out_dir/${stem}.time")
  system_s=$(awk -F': ' '/System time \(seconds\)/{print $2}' "$out_dir/${stem}.time")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n'     "$software" "$matrix" "$label" "$repeat" "$run_order" "$status"     "$maxrss" "$elapsed" "$user_s" "$system_s" >> "$out_dir/rss_summary.tsv"
  return "$status"
}

failures=0
run_order=0
for case_name in "${cases[@]}"; do
  run_order=$((run_order + 1))
  software="${case_name%%:*}"
  matrix="${case_name##*:}"
  if [[ "$software" == "HPmatrix" ]]; then
    module purge
    module load ifblup
    run_case "$software" "$matrix" "$run_order"       python "$script_dir/rss_hp_worker.py"       --matrix "$matrix" --label "$label" --code-dir "$code_dir"       --data-base "$data_base" --prepared-dir "$prepared_dir" || failures=$((failures + 1))
  else
    module purge
    module load env/r-breeding/4.5
    run_case "$software" "$matrix" "$run_order"       Rscript --vanilla "$script_dir/rss_r_worker.R"       --matrix "$matrix" --label "$label" --data-base "$data_base"       --legacy-results "$legacy_results" --prepared-dir "$prepared_dir" || failures=$((failures + 1))
  fi
done

{
  echo "failures=$failures"
  echo "finished=$(date -Is)"
} >> "$out_dir/manifest.txt"

cat "$out_dir/rss_summary.tsv"
if [[ "$failures" -ne 0 ]]; then
  exit 1
fi
