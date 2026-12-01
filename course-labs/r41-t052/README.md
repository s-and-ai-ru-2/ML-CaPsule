# R41-T052: Deterministic split manifest

This lab writes an explicit manifest for a six-row synthetic formula fixture: train `r1`–`r4`, validation `r5`, and test `r6`. It is not Sonar data and supports no real-world performance claims.

`build_manifest` returns the fixed IDs in stable order. `validate_manifest` requires complete, disjoint assignment and can additionally enforce group/user separation and strictly chronological train-before-validation-before-test times. Group and user identifiers must be non-empty strings or integers.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r41-t052 -p 'test_*.py'
```

Only Python's standard library is used.
