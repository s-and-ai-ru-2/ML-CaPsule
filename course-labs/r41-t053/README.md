# R41-T053: Training-mean regression baseline

This lab fits the simplest regression baseline: the mean target from the training IDs only. Its six-row formula fixture is synthetic (`target = 2*x1 + 1`) and is not Laptop prices data; results are pipeline checks, not real-world performance.

The fixed training targets are `1, 3, 5, 7`, so the baseline predicts `4` for validation `r5` and test `r6`. Their MAEs are reported separately. Held-out target values are never read while fitting.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r41-t053 -p 'test_*.py'
```

Only Python's standard library is used.
