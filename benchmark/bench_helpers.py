"""Shared helpers for the cross-platform benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from pysnptools.snpreader import Bed, SnpData
except ImportError:  # pragma: no cover
    Bed = None
    SnpData = None


def make_plink_prefix(individuals: int, markers: int, seed: int = 0) -> Path:
    """Write a synthetic PLINK prefix and return it (requires pysnptools)."""

    if Bed is None:
        raise ImportError("pysnptools 未安装，无法生成 PLINK 输入")
    rng = np.random.default_rng(seed)
    frequencies = rng.uniform(0.05, 0.5, size=markers)
    uniforms = rng.random((individuals, markers))
    dosage = np.where(
        uniforms < frequencies**2,
        2,
        np.where(uniforms < 2 * frequencies * (1 - frequencies) + frequencies**2, 1, 0),
    ).astype(np.float64)
    dosage[rng.random((individuals, markers)) < 0.01] = np.nan
    data = SnpData(
        iid=[("family", str(index + 1)) for index in range(individuals)],
        sid=[f"m{index}" for index in range(markers)],
        val=dosage,
        pos=np.stack(
            [
                np.zeros(markers, dtype=np.int64),
                np.arange(markers, dtype=np.int64),
                np.zeros(markers, dtype=np.float64),
            ],
            axis=1,
        ),
    )
    prefix = f"crossbench_geno_{individuals}_{markers}"
    Bed.write(prefix, data)
    return Path(prefix)
