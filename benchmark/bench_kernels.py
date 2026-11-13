#!/usr/bin/env python3
"""Stage-level benchmarks for qgmatrix on the current machine.

Measures the numerical stages that dominate real pipelines (tabular A,
Henderson A^-1, G/D_G grams, full-sib D_A^-1, single-step H/H^-1) with the
portable NumPy fallback and, when built in place, the optional native
kernels.  The same script runs unchanged on x86-64 and aarch64; that is the
cross-architecture acceptance evidence.

Examples
--------
    python benchmark/bench_kernels.py --pedigree-sizes 10000 50000
    python benchmark/bench_kernels.py --compare --output results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qgmatrix import _accel, api  # noqa: E402

try:
    from pysnptools.snpreader import Bed, SnpData
except ImportError:  # pragma: no cover
    Bed = None
    SnpData = None


def _platform_record() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "native_available": _accel.NATIVE_AVAILABLE,
        "native_kernels": _accel.native_status()["kernels"],
    }


def generate_pedigree(
    individual_count: int, seed: int = 0, family_size: int = 1
) -> tuple[Path, int]:
    """Write a random parent-before-offspring pedigree and return its path.

    ``family_size > 1`` groups offspring into full-sib families, which is the
    pedigree shape that selects the compressed full-sib D_A^-1 path.
    """

    rng = np.random.default_rng(seed)
    founder_count = max(2, individual_count // 5)
    lines = []
    index = 1
    while index <= individual_count:
        if index <= founder_count:
            lines.append(f"{index} 0 0")
            index += 1
            continue
        sire = int(rng.integers(1, index))
        dam = int(rng.integers(1, index))
        for child in range(index, min(index + family_size, individual_count + 1)):
            lines.append(f"{child} {sire} {dam}")
        index += family_size
    target = Path(f"bench_pedigree_{individual_count}.txt")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target, founder_count


def generate_plink(
    individual_count: int, marker_count: int, seed: int = 0
) -> Path | None:
    """Write a synthetic PLINK prefix with variable missingness."""

    if Bed is None:
        return None
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(0.05, 0.5, size=marker_count)
    uniforms = rng.random((individual_count, marker_count))
    dosage = np.where(
        uniforms < frequencies**2,
        2,
        np.where(uniforms < 2 * frequencies * (1 - frequencies) + frequencies**2, 1, 0),
    ).astype(np.float64)
    missing = rng.random((individual_count, marker_count)) < 0.01
    dosage[missing] = np.nan
    data = SnpData(
        # IDs start at 1 to match the pedigree generator's ID space so the
        # single-step H stages can pair A and G individuals directly.
        iid=[("family", str(index + 1)) for index in range(individual_count)],
        sid=[f"m{index}" for index in range(marker_count)],
        val=dosage,
        pos=np.stack(
            [
                np.zeros(marker_count, dtype=np.int64),
                np.arange(marker_count, dtype=np.int64),
                np.zeros(marker_count, dtype=np.float64),
            ],
            axis=1,
        ),
    )
    prefix = f"bench_geno_{individual_count}_{marker_count}"
    Bed.write(prefix, data)
    return Path(prefix)


def timed_call(function, *args, repeats: int = 1, **kwargs):
    """Return (result, best_seconds)."""

    timings = []
    result = None
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        timings.append(time.perf_counter() - start)
    return result, min(timings)


def run_stage_set(args, native_mode: str) -> dict[str, dict[str, object]]:
    """Run every requested stage once under one acceleration policy."""

    if native_mode == "fallback":
        _accel._native_core = None
    results: dict[str, dict[str, object]] = {}

    for size in args.pedigree_sizes:
        pedigree_path, _ = generate_pedigree(size, family_size=args.family_size)
        additive, elapsed = timed_call(
            api.build_a, str(pedigree_path), repeats=args.repeats
        )
        results[f"A_tabular_n{size}"] = {"seconds": elapsed, "n": size}

        inverse, elapsed = timed_call(
            api.build_a_inverse, str(pedigree_path), repeats=args.repeats
        )
        results[f"A_inverse_henderson_n{size}"] = {
            "seconds": elapsed,
            "n": size,
            "residual_frobenius": inverse.diagnostics.residual_frobenius,
        }
        del inverse

        dominance_inverse, elapsed = timed_call(
            api.build_da_inverse, str(pedigree_path), repeats=args.repeats
        )
        results[f"DA_inverse_fullsib_n{size}"] = {
            "seconds": elapsed,
            "n": size,
            "method": dominance_inverse.metadata.get("selected_inverse_method"),
        }
        del dominance_inverse
        pedigree_path.unlink(missing_ok=True)

    if args.genotype_sizes and Bed is not None:
        for individuals, markers in args.genotype_sizes:
            prefix = generate_plink(individuals, markers)
            if prefix is None:
                continue
            genomic, elapsed = timed_call(
                api.build_g,
                str(prefix),
                bending_val=0.01,
                repeats=args.repeats,
            )
            results[f"G_vanraden_n{individuals}_m{markers}"] = {
                "seconds": elapsed,
                "n": individuals,
                "markers": markers,
            }

            dominance, elapsed = timed_call(
                api.build_dg,
                str(prefix),
                bending_val=0.0,
                repeats=args.repeats,
            )
            results[f"D_G_vitezica_n{individuals}_m{markers}"] = {
                "seconds": elapsed,
                "n": individuals,
                "markers": markers,
            }

            genomic_inverse, elapsed = timed_call(
                api.build_g_inverse,
                str(prefix),
                bending_val=0.01,
                repeats=args.repeats,
            )
            results[f"G_inverse_n{individuals}_m{markers}"] = {
                "seconds": elapsed,
                "n": individuals,
                "markers": markers,
                "method": genomic_inverse.diagnostics.method,
            }
            del genomic_inverse

            if args.single_step:
                pedigree_path, _ = generate_pedigree(
                    individuals, seed=1, family_size=args.family_size
                )
                base = api.build_a(str(pedigree_path))
                _, elapsed_strict = timed_call(
                    api.build_h_inverse,
                    base,
                    genomic,
                    reverify_integrity=True,
                )
                _, elapsed_relaxed = timed_call(
                    api.build_h_inverse,
                    base,
                    genomic,
                    reverify_integrity=False,
                )
                results[f"H_inverse_strict_n{individuals}"] = {
                    "seconds": elapsed_strict,
                    "n": individuals,
                }
                results[f"H_inverse_relaxed_n{individuals}"] = {
                    "seconds": elapsed_relaxed,
                    "n": individuals,
                }
                pedigree_path.unlink(missing_ok=True)

            for suffix in (".bed", ".bim", ".fam"):
                Path(str(prefix) + suffix).unlink(missing_ok=True)
    elif args.genotype_sizes and Bed is None:
        results["G_vanraden"] = {
            "seconds": None,
            "note": "pysnptools 未安装，跳过基因型阶段",
        }

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pedigree-sizes",
        type=int,
        nargs="*",
        default=[10000],
        help="个体数列表用于系谱阶段（默认 10000）",
    )
    parser.add_argument(
        "--genotype-sizes",
        type=int,
        nargs="*",
        default=[],
        help="基因型阶段规格，格式 n_individuals n_markers 成对给出，如 --genotype-sizes 5000 20000",
    )
    parser.add_argument(
        "--single-step",
        action="store_true",
        help="额外测量 H/H⁻¹ 组装（需要基因型阶段）",
    )
    parser.add_argument(
        "--family-size",
        type=int,
        default=1,
        help="全同胞家系大小（大于 1 时 D_A^-1 走压缩全同胞路径）",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="每阶段重复次数，取最优值（默认 1）",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="同时测量回退与 native 并输出加速比",
    )
    parser.add_argument("--output", type=str, default=None, help="JSON 输出路径")
    args = parser.parse_args()

    genotype_pairs: list[tuple[int, int]] = []
    flat = list(args.genotype_sizes)
    for index in range(0, len(flat) - 1, 2):
        genotype_pairs.append((flat[index], flat[index + 1]))
    args.genotype_sizes = genotype_pairs

    report: dict[str, object] = {
        "platform": _platform_record(),
        "stages": {},
    }

    if args.compare:
        # Capture the native module BEFORE the fallback pass clobbers it.
        native_module = _accel._native_core
        fallback = run_stage_set(args, "fallback")
        _accel._native_core = native_module
        if native_module is None:
            report["stages"] = {
                name: {**record, "mode": "fallback_only"}
                for name, record in fallback.items()
            }
        else:
            native = run_stage_set(args, "native")
            for name in fallback:
                fallback_seconds = fallback[name]["seconds"]
                native_seconds = native.get(name, {}).get("seconds")
                entry = {
                    "fallback_seconds": fallback_seconds,
                    "native_seconds": native_seconds,
                    "mode": "compared",
                }
                entry.update(
                    {k: v for k, v in fallback[name].items() if k != "seconds"}
                )
                if (
                    fallback_seconds
                    and native_seconds
                    and native_seconds > 0
                    and isinstance(fallback_seconds, (int, float))
                ):
                    entry["speedup"] = fallback_seconds / native_seconds
                report["stages"][name] = entry
    else:
        mode = "native" if _accel.NATIVE_AVAILABLE else "fallback"
        report["stages"] = {
            name: {**record, "mode": mode}
            for name, record in run_stage_set(args, mode).items()
        }

    rendered = json.dumps(report, indent=2, ensure_ascii=False, default=float)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
