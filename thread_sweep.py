#!/usr/bin/env python3
"""BLAS/OMP thread sweet-spot probe for one machine.

Run as: OPENBLAS_NUM_THREADS=T python3 thread_sweep.py
"""
import os
import time

import numpy as np
from scipy.linalg.blas import dsyrk


def main():
    threads = os.environ.get("OPENBLAS_NUM_THREADS", "?")
    n, m = 6000, 2000
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((n, m))
    acc = np.zeros((n, n), order="F")
    start = time.perf_counter()
    dsyrk(alpha=1.0, a=Z.T, trans=1, beta=1.0, c=acc, lower=0, overwrite_c=1)
    elapsed = time.perf_counter() - start
    gflops = n * n * m / elapsed / 1e9
    # Cholesky factorization probe (LAPACK dpotrf path)
    matrix = np.linalg.cholesky(acc + n * np.eye(n))
    cholesky_seconds = 0.0  # measured inline below for clarity
    start = time.perf_counter()
    for _ in range(1):
        np.linalg.cholesky(acc + n * np.eye(n))
    cholesky_seconds = time.perf_counter() - start
    print(
        f"threads={threads:>3}  dsyrk={elapsed:7.3f}s ({gflops:7.1f} GFLOP/s)"
        f"  cholesky={cholesky_seconds:6.3f}s "
        f"({n**3 / 3 / cholesky_seconds / 1e9:7.1f} GFLOP/s)"
    )


if __name__ == "__main__":
    main()
