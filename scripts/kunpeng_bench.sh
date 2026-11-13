#!/usr/bin/env bash
# Launch the qgmatrix compare benchmark on the Kunpeng server.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=32
export OPENBLAS_NUM_THREADS=32
rm -f bench_kunpeng.json bench_kunpeng.log
nohup python3 benchmark/bench_kernels.py \
  --pedigree-sizes 10000 30000 \
  --family-size 4 \
  --compare \
  --output bench_kunpeng.json \
  > bench_kunpeng.log 2>&1 &
echo "launched pid $!"
sleep 2
pgrep -f "python3 benchmark/bench_kernels" >/dev/null && echo CONFIRMED_RUNNING
