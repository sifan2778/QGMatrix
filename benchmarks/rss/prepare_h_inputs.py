#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def locate_dataset(data_base, label):
    label_dir = os.path.join(data_base, label)
    candidates = sorted(
        d for d in os.listdir(label_dir) if "Simer_Data_plink" in d
    )
    if len(candidates) != 1:
        raise RuntimeError(f"expected one SIMER directory for {label}, got {candidates}")
    return os.path.join(label_dir, candidates[0], "replication1", label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--data-base", required=True)
    parser.add_argument("--prepared-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.prepared_dir, exist_ok=True)

    meta_path = os.path.join(args.prepared_dir, f"{args.label}_meta.json")
    required = [
        os.path.join(args.prepared_dir, f"{args.label}_{name}")
        for name in ("A.npy", "G.npy", "A.csv", "G.csv", "ids_A.txt", "ids_G.txt")
    ]
    if os.path.exists(meta_path) and all(os.path.exists(path) for path in required):
        with open(meta_path, encoding="utf-8") as handle:
            print("READY " + json.dumps(json.load(handle), sort_keys=True))
        return

    sys.path.insert(0, args.code_dir)
    from build_all_matrices import (
        build_a_matrix_tabular,
        build_g_matrix_vanraden,
        load_pedigree,
        renumber_pedigree,
    )

    prefix = locate_dataset(args.data_base, args.label)
    ped = renumber_pedigree(load_pedigree(prefix + ".ped"))
    A, ids_A = build_a_matrix_tabular(ped)
    G, ids_G = build_g_matrix_vanraden(prefix, bending_val=0.01, block_size=2048)

    for name, arr, matrix_ids in (("A", A, ids_A), ("G", G, ids_G)):
        npy_path = os.path.join(args.prepared_dir, f"{args.label}_{name}.npy")
        csv_path = os.path.join(args.prepared_dir, f"{args.label}_{name}.csv")
        ids_path = os.path.join(args.prepared_dir, f"{args.label}_ids_{name}.txt")
        np.save(npy_path, arr, allow_pickle=False)
        pd.DataFrame(arr).to_csv(
            csv_path, index=False, header=False, float_format="%.17g"
        )
        with open(ids_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(str(value) for value in matrix_ids) + "\n")
        print(f"CREATED {name} {arr.shape} ids={len(matrix_ids)}")

    meta = {
        "label": args.label,
        "A_shape": list(A.shape),
        "G_shape": list(G.shape),
        "A_ids": len(ids_A),
        "G_ids": len(ids_G),
        "source": "current HPmatrix_verified",
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)
    print("META " + json.dumps(meta, sort_keys=True))


if __name__ == "__main__":
    main()
