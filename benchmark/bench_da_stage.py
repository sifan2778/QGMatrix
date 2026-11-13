#!/usr/bin/env python3
"""Time the full-sib D_A^-1 stage at one size under one acceleration policy."""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from qgmatrix import _accel, api  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=30000)
    parser.add_argument("--family-size", type=int, default=4)
    parser.add_argument("--mode", choices=["native", "fallback"], required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.mode == "fallback":
        _accel._native_core = None

    rng_lines = []
    founder_count = max(2, args.size // 5)
    index = 1
    import numpy as np

    rng = np.random.default_rng(0)
    while index <= args.size:
        if index <= founder_count:
            rng_lines.append(f"{index} 0 0")
            index += 1
            continue
        sire = int(rng.integers(1, index))
        dam = int(rng.integers(1, index))
        for child in range(index, min(index + args.family_size, args.size + 1)):
            rng_lines.append(f"{child} {sire} {dam}")
        index += args.family_size
    pedigree_path = REPO / f"da_bench_{args.size}.txt"
    pedigree_path.write_text("\n".join(rng_lines) + "\n", encoding="utf-8")

    start = time.perf_counter()
    result = api.build_da_inverse(str(pedigree_path))
    elapsed = time.perf_counter() - start
    pedigree_path.unlink(missing_ok=True)

    try:
        thp_state = (
            Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().strip()
        )
    except OSError:
        thp_state = "unavailable"
    record = {
        "mode": args.mode,
        "n": args.size,
        "seconds": elapsed,
        "method": result.metadata.get("selected_inverse_method"),
        "native_available": _accel.NATIVE_AVAILABLE,
        "thp": thp_state,
    }
    print(json.dumps(record))
    if args.output:
        Path(args.output).write_text(json.dumps(record) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
