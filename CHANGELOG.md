# Changelog

## 0.1.0 paper reproducibility snapshot 2026-09-13

- Includes the validated builders for A, G, D_A, D_G, E, H, and H_D.
- Corrects pedigree-header handling and rejects duplicate or missing pedigree IDs.
- Uses the unregularized A22 block and a configurable ridge on G22 when constructing H and H_D.
- Makes pseudoinverse fallback explicit in `safe_inv_spd` and recomputes true CG and PCG residuals.
- Adds deterministic regression tests, a small quick-start example, the unified RSS benchmark scripts, and compact manuscript result tables.
- Records the tested software environment and the end-to-end benchmark boundary.
