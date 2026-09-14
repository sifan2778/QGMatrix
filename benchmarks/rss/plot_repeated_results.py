#!/usr/bin/env python3
"""Regenerate manuscript Part 3 figures from rss_benchmark_summary.csv."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"HPmatrix": "#1f6fb2", "AGHmatrix": "#d95f02"}
STYLES = {"HPmatrix": "-", "AGHmatrix": "--"}
MARKERS = {"HPmatrix": "o", "AGHmatrix": "s"}
MATRIX_LABEL = {"A": "A", "G": "G", "DG": "D_G", "H": "H"}


def number_from_label(label: str, prefix: str) -> int:
    match = re.search(rf"{prefix}(\d+)k", label)
    if not match:
        raise ValueError(f"Cannot parse {prefix} scale from {label!r}")
    return int(match.group(1)) * 1000


def series(frame: pd.DataFrame, matrix: str, software: str, x_col: str):
    part = frame[(frame.matrix == matrix) & (frame.software == software)].sort_values(x_col)
    return part[x_col].to_numpy(), part


def plot_design(frame: pd.DataFrame, matrices: list[str], x_col: str, x_label: str,
                title: str, output: Path, log_x: bool = False) -> None:
    fig, axes = plt.subplots(2, len(matrices), figsize=(4.25 * len(matrices), 7.2), squeeze=False)
    for col, matrix in enumerate(matrices):
        for row, (median_col, min_col, max_col, ylabel) in enumerate([
            ("time_median_s", "time_min_s", "time_max_s", "Wall-clock time (s)"),
            ("rss_median_gib", "rss_min_gib", "rss_max_gib", "Peak RSS (GiB)"),
        ]):
            ax = axes[row, col]
            for software in ("HPmatrix", "AGHmatrix"):
                x, part = series(frame, matrix, software, x_col)
                y = part[median_col].to_numpy(dtype=float)
                lo = part[min_col].to_numpy(dtype=float)
                hi = part[max_col].to_numpy(dtype=float)
                ax.errorbar(
                    x, y, yerr=np.vstack((y - lo, hi - y)),
                    color=COLORS[software], linestyle=STYLES[software],
                    marker=MARKERS[software], linewidth=1.8, markersize=4.5,
                    capsize=2.5, label=software,
                )
            ax.set_yscale("log")
            if log_x:
                ax.set_xscale("log")
            ax.set_title(MATRIX_LABEL[matrix], fontweight="bold")
            ax.grid(True, which="both", alpha=0.28)
            ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel(x_label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(title, y=0.965, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.summary_csv)
    frame["n_ind"] = frame.label.map(lambda x: number_from_label(x, "N"))
    frame["n_snp"] = frame.label.map(lambda x: number_from_label(x, "M"))

    individual = frame[frame.label.str.startswith("ind_stress_")].copy()
    plot_design(
        individual, ["A", "G", "DG", "H"], "n_ind", "Individuals",
        "Individual scaling at 20,000 SNPs",
        args.output_dir / "figure1_individual_scaling.png",
    )
    marker = frame[frame.label.str.startswith("snp_stress_") & frame.matrix.isin(["G", "DG"])].copy()
    plot_design(
        marker, ["G", "DG"], "n_snp", "SNPs",
        "Marker scaling at 5,000 individuals",
        args.output_dir / "figure2_marker_scaling.png", log_x=True,
    )


if __name__ == "__main__":
    main()
