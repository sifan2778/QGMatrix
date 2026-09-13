#!/usr/bin/env bash
#SBATCH --job-name=hpmatrix-smoke
#SBATCH --partition=het01
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail
source /opt/Modules/current/init/bash
module purge
module load ifblup
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
python -m unittest discover -s tests -p 'test_*.py' -v
python examples/quickstart.py
python build_all_matrices.py build_H --help >/dev/null
