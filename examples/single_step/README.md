# Reuse a single-step inverse in BLUPF90+ and WOMBAT

This example uses six synthetic animals. Two ungenotyped parents have four genotyped offspring. Five animals have a phenotype. The remaining offspring (C2) still receives an estimated animal effect. All inputs are synthetic and separate from the PIC analyses.

## Run from the repository root

Use a fresh Python environment (tested with Python 3.13). Install the PLINK extra and run the script.

```sh
python -m pip install ".[plink]"
python examples/single_step/run.py
```

No external genetic evaluation program is required for this step. The script regenerates files in `examples/single_step/output/`. It reads animal, sire and dam IDs from `pedigree.txt` (0 denotes an unknown parent). Each row of `markers.txt` has an animal ID followed by eight allele counts. The script writes and reads PLINK BED/BIM/FAM with count_A1=False. Marker rows deliberately differ from pedigree order.

1. Construct A and the regularized genomic matrix G + 0.01 I. Assemble H and its structured inverse with unit weights.
2. Save and reload H_inv.npz with its identifiers and metadata. Check the maximum absolute identity residual against 1e-10.
3. Reverse genomic rows, columns and IDs together, rebuild the inverse and compare by ID. This checks order handling. It does not detect incorrect labels supplied at first entry.
4. Export 1-based lower-triangle triplets to Kinv.txt and upper-triangle triplets to animal.gin with a leading 0.0 line. Read both back and compare with the saved inverse.
5. Fit a fixed intercept with animal and residual variances both set to 0.5. Compare a direct covariance solution with the mixed-model equations and the six effects in [expected.tsv](expected.tsv).

A successful run prints PASS and the level-to-animal key with reference effects. The largest absolute identity residual was 1.03e-14 in the test run. The last digits may vary across numerical libraries. The parameter files are sized for this fixture.

## Optional external verification

Install BLUPF90+ and WOMBAT separately. From the repository root, run these commands in a shell where the executables are available. If you use modules, load the corresponding program before each command.

```sh
cd examples/single_step/output
blupf90+ blup.par --dense
wombat wombat.par --dense
python ../check_external.py
```

The checker reads solutions and RnSoln_animal.dat, checks that each level appears exactly once, and matches the levels to reference.tsv. It requires all three maximum absolute differences to be at most 1e-6. The tested Linux runs gave the following differences.

| Comparison | Maximum absolute difference |
| --- | ---: |
| BLUPF90+ vs direct solution | 3.45e-8 |
| WOMBAT vs direct solution | 4.55e-9 |
| BLUPF90+ vs WOMBAT | 3.00e-8 |

Use a fresh output directory when changing inputs. Rerun both programs before checking. The checker assumes the single-trait output columns used by these parameter files.
