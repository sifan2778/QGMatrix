"""Compare external solutions by level and report the corresponding animal IDs."""
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "output"


def effects(name, level_col):
    rows = np.loadtxt(OUT / name, skiprows=1, usecols=(0, 1, 2, 3), ndmin=2)
    if name == "solutions":
        rows = rows[(rows[:, 0] == 1) & (rows[:, 1] == 2)]
    rows = rows[rows[:, level_col].argsort()]
    np.testing.assert_array_equal(rows[:, level_col], np.arange(1, 7))
    return rows[:, 3]


ref = np.loadtxt(OUT / "reference.tsv", dtype=str, skiprows=1)
np.testing.assert_array_equal(ref[:, 0].astype(int), np.arange(1, 7))
target = ref[:, 2].astype(float)
b = effects("solutions", 2)
w = effects("RnSoln_animal.dat", 1)
print("animal   reference    BLUPF90+     WOMBAT")
for animal, u, x, y in zip(ref[:, 1], target, b, w):
    print(f"{animal:6} {u:11.7f} {x:11.7f} {y:11.7f}")
for name, x, y in [("BLUPF90+ vs reference", b, target),
                   ("WOMBAT vs reference", w, target),
                   ("BLUPF90+ vs WOMBAT", b, w)]:
    print(f"{name}: max absolute difference {abs(x-y).max():.3g}")
    np.testing.assert_allclose(x, y, atol=1e-6, rtol=0)
print("PASS")
