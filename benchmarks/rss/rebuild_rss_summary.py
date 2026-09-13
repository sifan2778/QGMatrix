#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


FIELDS = {
    "max_rss_kb": re.compile(r"Maximum resident set size \(kbytes\):\s*(\S+)"),
    "elapsed_external": re.compile(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)"),
    "user_s": re.compile(r"User time \(seconds\):\s*(\S+)"),
    "system_s": re.compile(r"System time \(seconds\):\s*(\S+)"),
    "status": re.compile(r"Exit status:\s*(\S+)"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    label = "unknown"
    manifest = args.run_dir / "manifest.txt"
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.startswith("label="):
                label = line.split("=", 1)[1]
    rows = []
    for time_path in sorted(args.run_dir.glob("*.time")):
        stem = time_path.stem
        if "_" not in stem:
            continue
        software, matrix = stem.rsplit("_", 1)
        text = time_path.read_text(errors="replace")
        values = {}
        for key, pattern in FIELDS.items():
            match = pattern.search(text)
            values[key] = match.group(1) if match else ""
        rows.append({
            "software": software,
            "matrix": matrix,
            "label": label,
            **values,
        })
    output = args.run_dir / "rss_summary.tsv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["software", "matrix", "label", "status", "max_rss_kb",
                        "elapsed_external", "user_s", "system_s"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
