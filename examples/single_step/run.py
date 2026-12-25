"""Build, verify and export a synthetic single-step additive inverse."""
import shutil
from pathlib import Path

import numpy as np
from pysnptools.snpreader import Bed, SnpData

from qgmatrix import (
    build_a, build_g, build_g_inverse, build_h, build_h_inverse,
    load_relationship_matrix,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
TRAITS = {"P1": 1.5, "P2": 2.4, "C1": 1.8, "C3": 4.0, "C4": 2.1}


def export(inv, ids, typed):
    """Write one-based inverse triplets, a shared ID key and model inputs."""
    for name in ("blup.par", "wombat.par"):
        shutil.copyfile(HERE / name, OUT / name)
    with (OUT / "Kinv.txt").open("w") as b, (OUT / "animal.gin").open("w") as w:
        w.write("0.0\n")
        for i, j in zip(*np.tril_indices(len(ids))):
            b.write(f"{i+1} {j+1} {inv[i,j]:.17g}\n")
            w.write(f"{j+1} {i+1} {inv[i,j]:.17g}\n")
    for name, lower in [("Kinv.txt", True), ("animal.gin", False)]:
        data = np.loadtxt(OUT / name, skiprows=0 if lower else 1)
        i, j = data[:, :2].astype(int).T - 1
        expected = np.tril_indices(len(ids)) if lower else np.triu_indices(len(ids))
        np.testing.assert_array_equal(sorted(zip(i, j)), sorted(zip(*expected)))
        restored = np.zeros_like(inv)
        restored[i, j] = restored[j, i] = data[:, 2]
        np.testing.assert_allclose(restored, inv, atol=1e-12, rtol=0)
    with (OUT / "animal.codes").open("w") as codes, (OUT / "pheno.txt").open("w") as pheno:
        for k, animal in enumerate(ids, 1):
            codes.write(f"{k} {k} {2 if animal in typed else 1}\n")
            if animal in TRAITS:
                pheno.write(f"{k} 1 {TRAITS[animal]}\n")


def main():
    OUT.mkdir(exist_ok=True)
    calls = np.loadtxt(HERE / "markers.txt", dtype=str)
    prefix = str(OUT / "genotypes")
    snps = SnpData(iid=np.array([["F", x] for x in calls[:, 0]]),
                   sid=np.array([f"s{i}" for i in range(1, calls.shape[1])]),
                   val=calls[:, 1:].astype(float))
    Bed.write(prefix, snps, count_A1=False)
    np.testing.assert_array_equal(Bed(prefix, count_A1=False).read().val, snps.val)
    a = build_a(str(HERE / "pedigree.txt"))
    g = build_g(prefix, bending_val=0.01)
    gi = build_g_inverse(prefix, bending_val=0.01, inverse_method="auto")
    h = build_h(a, g, tau=1, omega=1, lambda_reg=0)
    hi = build_h_inverse(a, g, genomic_inverse=gi, tau=1, omega=1)
    hi.save(OUT / "H_inv.npz")
    saved = load_relationship_matrix(OUT / "H_inv.npz")
    ids = list(saved.ids)
    np.testing.assert_array_equal(ids, h.ids)
    np.testing.assert_array_equal(ids, hi.ids)
    np.testing.assert_array_equal(saved.matrix, hi.matrix)
    np.testing.assert_array_equal(g.ids, calls[:, 0])
    np.testing.assert_array_equal(sorted(ids), sorted(["P1", "P2", "C1", "C2", "C3", "C4"]))
    residual = h.matrix @ saved.matrix - np.eye(len(ids))
    np.testing.assert_allclose(residual, 0, atol=1e-10, rtol=0)

    # Reverse both axes and the corresponding genomic labels.
    rev = (g.matrix[::-1, ::-1].copy(), list(g.ids)[::-1])
    other = build_h_inverse(a, rev, tau=1, omega=1)
    perm = [list(other.ids).index(x) for x in ids]
    np.testing.assert_allclose(other.matrix[np.ix_(perm, perm)], saved.matrix,
                               atol=1e-10, rtol=0)
    export(saved.matrix, ids, set(g.ids))

    # Independent solution via phenotypic covariance and a GLS intercept.
    obs = [ids.index(x) for x in TRAITS]
    y = np.array(list(TRAITS.values()))
    v = 0.5 * h.matrix[np.ix_(obs, obs)] + 0.5 * np.eye(len(obs))
    weights = np.linalg.solve(v, np.ones(len(obs)))
    mu = weights @ y / weights.sum()
    u = 0.5 * h.matrix[:, obs] @ np.linalg.solve(v, y - mu)
    # Check the mixed-model equations using the inverse exported above.
    z = np.eye(len(ids))[obs]
    x = np.column_stack((np.ones(len(obs)), z))
    lhs = x.T @ x
    lhs[1:, 1:] += saved.matrix
    np.testing.assert_allclose(np.linalg.solve(lhs, x.T @ y)[1:], u, atol=1e-10, rtol=0)
    with (OUT / "reference.tsv").open("w") as f:
        f.write("level\tanimal\teffect\n")
        for k, (animal, value) in enumerate(zip(ids, u), 1):
            f.write(f"{k}\t{animal}\t{value:.14g}\n")
    expected = np.loadtxt(HERE / "expected.tsv", dtype=str, skiprows=1)
    by_id = dict(zip(expected[:, 1], expected[:, 2].astype(float)))
    np.testing.assert_allclose(u, [by_id[i] for i in ids], atol=1e-10, rtol=0)
    print(f"PASS: 6 animals, 4 genotyped, max residual {abs(residual).max():.3g}")
    print((OUT / "reference.tsv").read_text())


if __name__ == "__main__":
    main()
