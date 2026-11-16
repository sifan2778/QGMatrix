#!/usr/bin/env bash
#SBATCH --job-name=qgm-cross
#SBATCH --partition=hom03
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=cross_%j.out
#SBATCH --error=cross_%j.err
set -euo pipefail
source /opt/Modules/current/init/bash
module purge
module load ifblup
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
cd "$SLURM_SUBMIT_DIR"
echo "=== node ==="
hostname -s
lscpu | grep -E "Model name|^CPU\(s\):|Thread|NUMA node\(s\)" | head -5
echo "=== affinity ==="
taskset -cp $$ | head -1
bash scripts/build_native.sh >/dev/null 2>&1 || true
echo "=== bench ==="
python benchmark/cross_bench.py --output cross_hom03.json
echo "=== done ==="
