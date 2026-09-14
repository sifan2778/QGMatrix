#!/bin/bash
#SBATCH --job-name=hpmatrix_simer
#SBATCH --partition=het01
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=50G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
: "${HP_BENCH_DATA:?Set HP_BENCH_DATA to a writable HET01 path before sbatch.}"

source /opt/Modules/current/init/bash
module purge
module load simer

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
Rscript "$repo_root/benchmarks/simulation/generate_benchmark_data.R" "$HP_BENCH_DATA"
