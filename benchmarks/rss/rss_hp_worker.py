#!/usr/bin/env python3
import argparse
import gc
import json
import os
import sys
import time

import numpy as np


def locate_dataset(data_base, label):
    label_dir = os.path.join(data_base, label)
    candidates = sorted(
        d for d in os.listdir(label_dir) if "Simer_Data_plink" in d
    )
    if len(candidates) != 1:
        raise RuntimeError(f"expected one SIMER directory for {label}, got {candidates}")
    data_dir = os.path.join(label_dir, candidates[0], "replication1")
    return os.path.join(data_dir, label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", choices=["A", "G", "DG", "H"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--data-base", required=True)
    parser.add_argument("--prepared-dir", required=True)
    args = parser.parse_args()

    sys.path.insert(0, args.code_dir)
    from build_all_matrices import (
        HMatrixBuilder,
        build_a_matrix_tabular,
        build_d_matrix_vitezica,
        build_g_matrix_vanraden,
        load_pedigree,
        renumber_pedigree,
    )

    prefix = locate_dataset(args.data_base, args.label)
    ped_file = prefix + ".ped"
    t0 = time.perf_counter()

    if args.matrix == "A":
        ped = renumber_pedigree(load_pedigree(ped_file))
        matrix, ids = build_a_matrix_tabular(ped)
    elif args.matrix == "G":
        matrix, ids = build_g_matrix_vanraden(
            prefix, bending_val=0.01, block_size=2048
        )
    elif args.matrix == "DG":
        matrix, ids = build_d_matrix_vitezica(prefix, block_size=2048)
    else:
        a_path = os.path.join(args.prepared_dir, f"{args.label}_A.npy")
        g_path = os.path.join(args.prepared_dir, f"{args.label}_G.npy")
        A = np.load(a_path, mmap_mode=None)
        G = np.load(g_path, mmap_mode=None)
        with open(
            os.path.join(args.prepared_dir, f"{args.label}_ids_A.txt"),
            encoding="utf-8",
        ) as handle:
            ids_A = [line.rstrip("\n") for line in handle]
        with open(
            os.path.join(args.prepared_dir, f"{args.label}_ids_G.txt"),
            encoding="utf-8",
        ) as handle:
            ids_G = [line.rstrip("\n") for line in handle]
        matrix, ids = HMatrixBuilder(A, ids_A, G, ids_G).compute(
            tau=1.0, omega=1.0, use_float32=False, lambda_reg=1e-4
        )

    elapsed = time.perf_counter() - t0
    checksum = float(matrix[0, 0] + matrix[-1, -1] + np.mean(np.diag(matrix)))
    payload = {
        "software": "HPmatrix",
        "matrix": args.matrix,
        "label": args.label,
        "shape": list(matrix.shape),
        "n_ids": len(ids),
        "elapsed_internal_s": elapsed,
        "checksum": checksum,
    }
    print("RESULT_JSON=" + json.dumps(payload, sort_keys=True))
    del matrix
    gc.collect()


if __name__ == "__main__":
    main()
