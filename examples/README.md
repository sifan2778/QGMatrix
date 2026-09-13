# Minimal example

From the repository root, run:

```bash
python examples/quickstart.py
```

The example accepts a pedigree with a header, constructs A and D_A, writes each matrix together with its ID vector, and checks the inverse of A. Generated files are written to `examples/output/`, which is ignored by Git.

PLINK-based G and D_G examples require BED/BIM/FAM files and `pysnptools`; see the main README for commands.
