#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path


LABEL_ORDER = [
    "ind_stress_N1k_M20k",
    "ind_stress_N3k_M20k",
    "ind_stress_N5k_M20k",
    "ind_stress_N8k_M20k",
    "ind_stress_N10k_M20k",
    "snp_stress_N5k_M5k",
    "snp_stress_N5k_M10k",
    "snp_stress_N5k_M20k",
    "snp_stress_N5k_M50k",
    "snp_stress_N5k_M100k",
]
MATRIX_ORDER = ["A", "G", "DG", "H"]


def elapsed_seconds(value):
    parts = [float(piece) for piece in value.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"unrecognized elapsed time: {value}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_root", type=Path)
    args = parser.parse_args()
    root = args.batch_root.resolve()
    files = sorted(root.glob("*/rss_summary.tsv"))
    if len(files) != 10:
        raise RuntimeError(f"expected 10 task summaries under {root}, found {len(files)}")

    rows = []
    for path in files:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                row["status"] = int(row["status"])
                row["max_rss_kb"] = int(row["max_rss_kb"])
                row["max_rss_gib"] = row["max_rss_kb"] / 1048576.0
                row["elapsed_external_s"] = elapsed_seconds(row["elapsed_external"])
                row["user_s"] = float(row["user_s"])
                row["system_s"] = float(row["system_s"])
                rows.append(row)

    if len(rows) != 80:
        raise RuntimeError(f"expected 80 measurements, found {len(rows)}")
    failures = [row for row in rows if row["status"] != 0]
    if failures:
        raise RuntimeError(f"nonzero measurement statuses: {failures}")

    label_rank = {label: i for i, label in enumerate(LABEL_ORDER)}
    matrix_rank = {matrix: i for i, matrix in enumerate(MATRIX_ORDER)}
    rows.sort(key=lambda row: (
        label_rank[row["label"]], matrix_rank[row["matrix"]], row["software"]
    ))

    long_path = root / "rss_benchmark_long.csv"
    long_fields = [
        "software", "matrix", "label", "status", "max_rss_kb", "max_rss_gib",
        "elapsed_external", "elapsed_external_s", "user_s", "system_s",
    ]
    with long_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=long_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in long_fields})

    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row["label"], row["matrix"])][row["software"]] = row

    comparison = []
    for label in LABEL_ORDER:
        for matrix in MATRIX_ORDER:
            pair = grouped[(label, matrix)]
            hp = pair["HPmatrix"]
            agh = pair["AGHmatrix"]
            comparison.append({
                "label": label,
                "matrix": matrix,
                "hp_time_s": hp["elapsed_external_s"],
                "agh_time_s": agh["elapsed_external_s"],
                "time_speedup_agh_over_hp": agh["elapsed_external_s"] / hp["elapsed_external_s"],
                "hp_peak_rss_gib": hp["max_rss_gib"],
                "agh_peak_rss_gib": agh["max_rss_gib"],
                "rss_ratio_agh_over_hp": agh["max_rss_gib"] / hp["max_rss_gib"],
            })

    comparison_path = root / "rss_benchmark_comparison.csv"
    with comparison_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)

    report_path = root / "rss_benchmark_summary.md"
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write("# Part 3 统一进程级 RSS 基准结果\n\n")
        handle.write("所有测试均使用 `/usr/bin/time -v`，数值库线程固定为 1，数组任务顺序运行。\n\n")
        handle.write("`time_speedup_agh_over_hp > 1` 表示 HPmatrix 更快；")
        handle.write("`rss_ratio_agh_over_hp > 1` 表示 HPmatrix 峰值内存更低。\n\n")
        handle.write("| 数据集 | 矩阵 | HP 时间 s | AGH 时间 s | 时间比 | HP RSS GiB | AGH RSS GiB | RSS 比 |\n")
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in comparison:
            handle.write(
                f"| {row['label']} | {row['matrix']} | {row['hp_time_s']:.2f} | "
                f"{row['agh_time_s']:.2f} | {row['time_speedup_agh_over_hp']:.2f} | "
                f"{row['hp_peak_rss_gib']:.3f} | {row['agh_peak_rss_gib']:.3f} | "
                f"{row['rss_ratio_agh_over_hp']:.2f} |\n"
            )

    print(long_path)
    print(comparison_path)
    print(report_path)


if __name__ == "__main__":
    main()
