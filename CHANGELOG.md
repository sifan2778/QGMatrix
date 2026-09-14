# Changelog

## 0.1.1 repeated Part 3 benchmark 2026-09-14

- Repeats every software/design/matrix combination three times with randomized case order.
- Publishes all 240 process-level measurements and median, standard-deviation, and min–max summaries.
- Replaces Part 3 figures and performance ranges with the repeated-run results.
- Adds the fixed-seed simer data generator and a script that rebuilds both Part 3 figures from the summary table.
- Records one-CPU, 64-GiB HET01 resource settings and the native-input comparison boundary.

## 0.1.0 paper reproducibility snapshot 2026-09-13

- Includes the validated builders for A, G, D_A, D_G, E, H, and H_D.
- Corrects pedigree-header handling and rejects duplicate or missing pedigree IDs.
- Uses the unregularized A22 block and a configurable ridge on G22 when constructing H and H_D.
- Makes pseudoinverse fallback explicit in `safe_inv_spd` and recomputes true CG and PCG residuals.
- Adds deterministic regression tests, a small quick-start example, the unified RSS benchmark scripts, and compact manuscript result tables.
- Records the tested software environment and the end-to-end benchmark boundary.
