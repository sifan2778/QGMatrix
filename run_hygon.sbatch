#!/bin/bash
#SBATCH --job-name=qgm-hygon
#SBATCH -p kshdtest
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=dcu:1
#SBATCH --mem=16G
#SBATCH -o run_%j.out
#SBATCH -e run_%j.err
source /etc/profile
export PATH="$HOME/qgm-env/bin:$PATH"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
cd "$HOME/qgmatrix-hygon"

echo "=== node ==="
hostname
lscpu | grep -E "Model name|^CPU\(s\):" | head -2

echo "=== build native ==="
if ! bash scripts/build_native.sh; then
    echo "native -march=native failed; retrying with znver1"
    sed -i "s/-march=native/-march=znver1/" scripts/build_native.sh
    bash scripts/build_native.sh
fi
python -c "from qgmatrix import _accel; print(_accel.native_status())"

echo "=== pytest ==="
python -m pytest -q
echo "PYTEST_EXIT=$?"

echo "=== bench compare n=10000 ==="
python benchmark/bench_kernels.py \
  --pedigree-sizes 10000 \
  --family-size 4 \
  --genotype-sizes 2000 4000 \
  --compare \
  --output bench_hygon.json
echo "=== done ==="
