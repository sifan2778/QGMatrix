# Contributing

Work on a branch and keep changes limited to one numerical or workflow issue. Add a deterministic regression test when a error handling, matrix definitions, ID ordering, or numerical output changes. Run `python -m unittest discover -s tests -p "test_*.py" -v` before opening a pull request.

Do not commit private data, full genotype files, generated dense matrices, Slurm logs, credentials, or personal absolute paths. Keep matrix values and IDs together. A change to regularization, allele-frequency estimation, missing-value handling, or matrix scaling must be described in both the code and the pull request because it changes the numerical definition.

No open-source license has been assigned yet. External redistribution should wait until the authors choose a license and complete manuscript review.
