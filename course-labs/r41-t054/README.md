# R41-T054: Explicit evaluation metrics

This lab includes six fictional text rows (`t1`–`t6`) with binary labels. They are a pipeline fixture, not the BBC news corpus; no training or real-world performance claim is made. The metric examples below use their own explicit truth/prediction vectors and do not fit a model or define a dataset split.

Classification uses **binary averaging for positive label `1`**. Precision or recall with a zero denominator is defined as `0.0`. Regression MAE is the arithmetic mean of absolute errors and rejects empty or mismatched inputs.

The specified classification example returns precision `0.5` and recall `0.5`; the regression example returns MAE `2/3`.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r41-t054 -p 'test_*.py'
```

Only Python's standard library is used.
