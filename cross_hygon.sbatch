#!/bin/bash
#SBATCH --job-name=qgm-cross
#SBATCH -p kshdtest
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=dcu:1
#SBATCH --hint=nomultithread
#SBATCH --mem=16G
#SBATCH -o cross_%j.out
#SBATCH -e cross_%j.err
source /etc/profile
export PATH="$HOME/qgm-env/bin:$PATH"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
cd "$HOME/qgm-cross"
echo "=== node ==="
hostname
lscpu | grep -E "Model name|^CPU\(s\):|NUMA node\(s\)" | head -3
echo "=== build native ==="
bash scripts/build_native.sh >/dev/null 2>&1 || true
echo "=== bench ==="
python benchmark/cross_bench.py --output cross_hygon.json
echo "=== done ==="
