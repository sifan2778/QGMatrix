#!/usr/bin/env python3
"""Cross-platform kernel benchmark for the multi-architecture adaptation note.

Runs identical workloads with an identical thread count on every platform so
the results can serve as adaptation evidence.  The three processors come from
different generations; the numbers are NOT a fair CPU performance shootout.

Every stage records four adaptation metrics:

  size            problem dimensions and nominal flops
  seconds         wall-clock time
  cpu_percent     average utilization of the REQUESTED cores
                  (= process cpu-time / wall / requested threads * 100),
                  measured by sampling /proc every 50 ms
  peak_rss_mb     peak resident memory observed during the stage

Stages (thread count is controlled by the caller via OPENBLAS/OMP env vars):
  dsyrk_1t      symmetric rank-k at 1 thread    (single-core efficiency)
  dsyrk         symmetric rank-k at full count  (G/D_G gram kernel)
  dgemm         general gemm                    (baseline BLAS-3)
  cholesky      dpotrf n=4000                   (factorization core)
  inverse       cho_factor + cho_solve(I) n=3000 (invert_spd core path)
  g_build       end-to-end VanRaden G, 2000 individuals x 4000 markers
  dg_build      end-to-end Vitezica D_G, same source
  g_inverse     build_g_inverse auto backend, same source

The single-thread stage runs in a child process with the BLAS pool pinned to
one thread; the end-to-end genotype stages require pysnptools and are skipped
with a note when it is absent.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform as pyplatform
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

N_SYRK, M_SYRK = 4000, 2000
N_CHOL = 4000
N_INV = 3000
GENO_N, GENO_M = 2000, 4000
_SAMPLE_INTERVAL = 0.05
_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100

_PROC_STAT = "/proc/self/stat"
_PROC_STATUS = "/proc/self/status"


def _process_cpu_seconds() -> float | None:
    try:
        fields = Path(_PROC_STAT).read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / _CLK_TCK
    except (OSError, IndexError, ValueError):
        return None


def _current_rss_mb() -> float | None:
    try:
        for line in Path(_PROC_STATUS).read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


class StageMonitor:
    """Sample process cpu time and RSS while a stage runs."""

    def __init__(self, requested_threads: int):
        self._threads = max(1, requested_threads)
        self._stop = threading.Event()
        self._peak_rss: float | None = 0.0
        self._start_cpu: float | None = None
        self._end_cpu: float | None = None
        self._start_wall = 0.0
        self._end_wall = 0.0
        self._sampler: threading.Thread | None = None

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            rss = _current_rss_mb()
            if rss is not None:
                self._peak_rss = max(self._peak_rss or 0.0, rss)
            self._stop.wait(_SAMPLE_INTERVAL)

    def __enter__(self) -> "StageMonitor":
        self._start_cpu = _process_cpu_seconds()
        self._start_wall = time.perf_counter()
        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._end_wall = time.perf_counter()
        self._end_cpu = _process_cpu_seconds()
        rss = _current_rss_mb()
        if rss is not None:
            self._peak_rss = max(self._peak_rss or 0.0, rss)
        self._stop.set()
        if self._sampler:
            self._sampler.join(timeout=1)

    def report(self) -> dict[str, float | None]:
        wall = self._end_wall - self._start_wall
        cpu_percent = None
        if self._end_cpu is not None and self._start_cpu is not None and wall > 0:
            cpu_percent = (
                (self._end_cpu - self._start_cpu) / wall / self._threads * 100.0
            )
        return {
            "cpu_percent": round(cpu_percent, 1) if cpu_percent is not None else None,
            "peak_rss_mb": (
                round(self._peak_rss, 1) if self._peak_rss is not None else None
            ),
        }


def _timed(function, requested_threads: int, size: dict[str, object], flops=None):
    with StageMonitor(requested_threads) as monitor:
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
    del result
    record: dict[str, object] = {
        "size": size,
        "seconds": round(elapsed, 3),
        **monitor.report(),
    }
    if flops:
        record["gflops"] = round(flops / elapsed / 1e9, 1)
    return record


def _requested_threads() -> int:
    try:
        return int(os.environ.get("OPENBLAS_NUM_THREADS", "1"))
    except ValueError:
        return 1


def _cpuinfo() -> tuple[str, str]:
    try:
        text = subprocess.run(
            ["lscpu"], capture_output=True, text=True, check=False
        ).stdout
        model = text.split("Model name:")[1].splitlines()[0].strip()
        numa = text.split("NUMA node(s):")[1].splitlines()[0].strip()
        return model, numa
    except (IndexError, OSError):
        return "", ""


def _platform_record() -> dict[str, object]:
    model, numa = _cpuinfo()
    return {
        "machine": pyplatform.machine(),
        "cpu_model": model,
        "numa_nodes": numa,
        "python": sys.version.split()[0],
        "requested_threads": _requested_threads(),
    }


def single_thread_stage() -> dict[str, object]:
    import numpy as np
    from scipy.linalg.blas import dsyrk

    rng = np.random.default_rng(0)
    block = rng.standard_normal((N_SYRK, M_SYRK))
    accumulator = np.zeros((N_SYRK, N_SYRK), order="F")

    def run():
        dsyrk(
            alpha=1.0,
            a=block.T,
            trans=1,
            beta=1.0,
            c=accumulator,
            lower=0,
            overwrite_c=1,
        )

    return _timed(
        run,
        requested_threads=1,
        size={"n": N_SYRK, "m": M_SYRK, "kernel": "dsyrk", "threads": 1},
        flops=N_SYRK * N_SYRK * M_SYRK,
    )


def main_stages() -> dict[str, dict[str, object]]:
    import numpy as np
    import scipy.linalg
    from scipy.linalg.blas import dsyrk

    from qgmatrix import api

    threads = _requested_threads()
    rng = np.random.default_rng(0)
    results: dict[str, dict[str, object]] = {}

    block = rng.standard_normal((N_SYRK, M_SYRK))
    accumulator = np.zeros((N_SYRK, N_SYRK), order="F")

    def run_dsyrk(block=block, accumulator=accumulator):
        dsyrk(
            alpha=1.0,
            a=block.T,
            trans=1,
            beta=1.0,
            c=accumulator,
            lower=0,
            overwrite_c=1,
        )

    results["dsyrk"] = _timed(
        run_dsyrk,
        threads,
        size={"n": N_SYRK, "m": M_SYRK, "kernel": "dsyrk", "threads": threads},
        flops=N_SYRK * N_SYRK * M_SYRK,
    )
    del accumulator

    other = rng.standard_normal((M_SYRK, N_SYRK))

    def run_dgemm(block=block, other=other):
        block @ other

    results["dgemm"] = _timed(
        run_dgemm,
        threads,
        size={"n": N_SYRK, "k": M_SYRK, "kernel": "dgemm", "threads": threads},
        flops=2 * N_SYRK * M_SYRK * N_SYRK,
    )
    del other

    symmetric = dsyrk(alpha=1.0, a=block.T, trans=1)
    symmetric = np.triu(symmetric) + np.triu(symmetric, 1).T
    # ZZ^T with m<n is rank-deficient; shift the diagonal to keep dpotrf happy.
    symmetric.flat[:: N_CHOL + 1] += N_CHOL
    del block

    def run_cholesky(symmetric=symmetric):
        scipy.linalg.cho_factor(symmetric, lower=True)

    results["cholesky"] = _timed(
        run_cholesky,
        threads,
        size={"n": N_CHOL, "kernel": "dpotrf", "threads": threads},
        flops=N_CHOL**3 / 3,
    )
    del symmetric

    matrix = np.eye(N_INV, dtype=np.float64)
    matrix += rng.random((N_INV, N_INV)) * 0.01
    matrix = (matrix + matrix.T) / 2

    def run_inverse(matrix=matrix):
        scipy.linalg.cho_solve(
            scipy.linalg.cho_factor(matrix, lower=True), np.eye(N_INV)
        )

    results["inverse"] = _timed(
        run_inverse,
        threads,
        size={"n": N_INV, "kernel": "cho_factor+cho_solve", "threads": threads},
        flops=(4.0 / 3.0) * N_INV**3,
    )
    del matrix

    try:
        from bench_helpers import make_plink_prefix
    except ImportError:
        results["g_build"] = {"note": "pysnptools 未安装，跳过端到端基因型阶段"}
        return results

    prefix = make_plink_prefix(GENO_N, GENO_M)
    try:
        # Builders log to stdout; keep this script's stdout pure JSON.
        def _quiet(call):
            with contextlib.redirect_stdout(io.StringIO()):
                return call()

        results["g_build"] = _timed(
            lambda: _quiet(lambda: api.build_g(str(prefix), bending_val=0.01)),
            threads,
            size={
                "individuals": GENO_N,
                "markers": GENO_M,
                "kernel": "vanraden dsyrk pipeline",
                "threads": threads,
            },
        )
        results["dg_build"] = _timed(
            lambda: _quiet(lambda: api.build_dg(str(prefix), bending_val=0.0)),
            threads,
            size={
                "individuals": GENO_N,
                "markers": GENO_M,
                "kernel": "vitezica dsyrk pipeline",
                "threads": threads,
            },
        )
        results["g_inverse"] = _timed(
            lambda: _quiet(
                lambda: api.build_g_inverse(
                    str(prefix), bending_val=0.01, lambda_reg=0.0
                )
            ),
            threads,
            size={
                "individuals": GENO_N,
                "markers": GENO_M,
                "kernel": "auto (cholesky/woodbury)",
                "threads": threads,
            },
        )
    finally:
        for suffix in (".bed", ".bim", ".fam"):
            Path(str(prefix) + suffix).unlink(missing_ok=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    parser.add_argument("--single-only", action="store_true")
    args = parser.parse_args()

    record: dict[str, object] = {"platform": _platform_record(), "stages": {}}

    if args.single_only:
        record["stages"]["dsyrk_1t"] = single_thread_stage()
    else:
        environment = dict(os.environ)
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["OMP_NUM_THREADS"] = "1"
        child = subprocess.run(
            [sys.executable, __file__, "--single-only"],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if child.returncode == 0:
            single = json.loads(child.stdout)
            record["stages"]["dsyrk_1t"] = single["stages"]["dsyrk_1t"]
        else:
            record["stages"]["dsyrk_1t"] = {"error": child.stderr[-300:]}
        record["stages"].update(main_stages())

    rendered = json.dumps(record, indent=2, ensure_ascii=False, default=float)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
