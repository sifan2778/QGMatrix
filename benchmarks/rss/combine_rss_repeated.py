#!/usr/bin/env python3
import argparse
import csv
import statistics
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
SOFTWARE_ORDER = ["HPmatrix", "AGHmatrix"]

def elapsed_seconds(value):
    parts = [float(piece) for piece in value.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"unrecognized elapsed time: {value}")

def stats(values):
    values = sorted(values)
    return {
        "n": len(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": values[0],
        "max": values[-1],
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch_root", type=Path)
    args = parser.parse_args()
    root = args.batch_root.resolve()
    files = sorted(root.glob("*/rss_summary.tsv"))
    if len(files) != 30:
        raise RuntimeError(f"expected 30 task summaries under {root}, found {len(files)}")

    rows = []
    for path in files:
        with path.open(newline="", encoding="utf-8") as handle:
            task_rows = list(csv.DictReader(handle, delimiter="\t"))
        if len(task_rows) != 8:
            raise RuntimeError(f"expected 8 measurements in {path}, found {len(task_rows)}")
        for row in task_rows:
            row["repeat"] = int(row["repeat"])
            row["run_order"] = int(row["run_order"])
            row["status"] = int(row["status"])
            row["max_rss_kb"] = int(row["max_rss_kb"])
            row["max_rss_gib"] = row["max_rss_kb"] / 1048576.0
            row["elapsed_external_s"] = elapsed_seconds(row["elapsed_external"])
            row["user_s"] = float(row["user_s"])
            row["system_s"] = float(row["system_s"])
            rows.append(row)

    if len(rows) != 240:
        raise RuntimeError(f"expected 240 measurements, found {len(rows)}")
    failures = [row for row in rows if row["status"] != 0]
    if failures:
        raise RuntimeError(f"{len(failures)} nonzero measurement statuses")

    label_rank = {value: i for i, value in enumerate(LABEL_ORDER)}
    matrix_rank = {value: i for i, value in enumerate(MATRIX_ORDER)}
    software_rank = {value: i for i, value in enumerate(SOFTWARE_ORDER)}
    rows.sort(key=lambda row: (
        label_rank[row["label"]], matrix_rank[row["matrix"]],
        software_rank[row["software"]], row["repeat"]
    ))

    long_fields = [
        "software", "matrix", "label", "repeat", "run_order", "status",
        "max_rss_kb", "max_rss_gib", "elapsed_external",
        "elapsed_external_s", "user_s", "system_s",
    ]
    with (root / "rss_benchmark_repeated_long.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=long_fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in long_fields} for row in rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["label"], row["matrix"], row["software"])].append(row)

    summary_rows = []
    for label in LABEL_ORDER:
        for matrix in MATRIX_ORDER:
            for software in SOFTWARE_ORDER:
                group = grouped[(label, matrix, software)]
                if len(group) != 3:
                    raise RuntimeError(f"expected 3 repeats for {(label, matrix, software)}, found {len(group)}")
                t = stats([row["elapsed_external_s"] for row in group])
                m = stats([row["max_rss_gib"] for row in group])
                summary_rows.append({
                    "label": label,
                    "matrix": matrix,
                    "software": software,
                    "n_repeats": t["n"],
                    "time_median_s": t["median"],
                    "time_mean_s": t["mean"],
                    "time_sd_s": t["sd"],
                    "time_min_s": t["min"],
                    "time_max_s": t["max"],
                    "rss_median_gib": m["median"],
                    "rss_mean_gib": m["mean"],
                    "rss_sd_gib": m["sd"],
                    "rss_min_gib": m["min"],
                    "rss_max_gib": m["max"],
                })

    with (root / "rss_benchmark_repeated_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    lookup = {(r["label"], r["matrix"], r["software"]): r for r in summary_rows}
    comparison = []
    for label in LABEL_ORDER:
        for matrix in MATRIX_ORDER:
            hp = lookup[(label, matrix, "HPmatrix")]
            agh = lookup[(label, matrix, "AGHmatrix")]
            comparison.append({
                "label": label,
                "matrix": matrix,
                "hp_time_median_s": hp["time_median_s"],
                "hp_time_min_s": hp["time_min_s"],
                "hp_time_max_s": hp["time_max_s"],
                "agh_time_median_s": agh["time_median_s"],
                "agh_time_min_s": agh["time_min_s"],
                "agh_time_max_s": agh["time_max_s"],
                "time_ratio_agh_over_hp": agh["time_median_s"] / hp["time_median_s"],
                "hp_rss_median_gib": hp["rss_median_gib"],
                "hp_rss_min_gib": hp["rss_min_gib"],
                "hp_rss_max_gib": hp["rss_max_gib"],
                "agh_rss_median_gib": agh["rss_median_gib"],
                "agh_rss_min_gib": agh["rss_min_gib"],
                "agh_rss_max_gib": agh["rss_max_gib"],
                "rss_ratio_agh_over_hp": agh["rss_median_gib"] / hp["rss_median_gib"],
            })
    with (root / "rss_benchmark_repeated_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)

    report = root / "rss_benchmark_repeated_summary.md"
    with report.open("w", encoding="utf-8") as handle:
        handle.write("# Part 3 三次重复、随机顺序基准结果\n\n")
        handle.write("每个数据集、矩阵和软件组合独立运行 3 次。每个数组任务内的 8 个软件×矩阵案例按固定随机种子打乱。")
        handle.write("数值库线程固定为 1，时间和峰值 RSS 均由 /usr/bin/time -v 测量。\n\n")
        handle.write("表内为中位数（最小值–最大值）。时间比或 RSS 比大于 1 分别表示 HPmatrix 更快或峰值内存更低。\n\n")
        handle.write("| 数据集 | 矩阵 | HP 时间 s | AGH 时间 s | 时间比 | HP RSS GiB | AGH RSS GiB | RSS 比 |\n")
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in comparison:
            handle.write(
                f"| {row['label']} | {row['matrix']} | "
                f"{row['hp_time_median_s']:.2f} ({row['hp_time_min_s']:.2f}–{row['hp_time_max_s']:.2f}) | "
                f"{row['agh_time_median_s']:.2f} ({row['agh_time_min_s']:.2f}–{row['agh_time_max_s']:.2f}) | "
                f"{row['time_ratio_agh_over_hp']:.2f} | "
                f"{row['hp_rss_median_gib']:.3f} ({row['hp_rss_min_gib']:.3f}–{row['hp_rss_max_gib']:.3f}) | "
                f"{row['agh_rss_median_gib']:.3f} ({row['agh_rss_min_gib']:.3f}–{row['agh_rss_max_gib']:.3f}) | "
                f"{row['rss_ratio_agh_over_hp']:.2f} |\n"
            )

    for name in [
        "rss_benchmark_repeated_long.csv",
        "rss_benchmark_repeated_summary.csv",
        "rss_benchmark_repeated_comparison.csv",
        "rss_benchmark_repeated_summary.md",
    ]:
        print(root / name)

if __name__ == "__main__":
    main()
