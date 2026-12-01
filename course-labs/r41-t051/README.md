# R41-T051: Regression schema validation

This lab validates the declared regression row contract `(record_id, x1, x2, target)`. Its six-row fixture is synthetic and formula-generated (`target = 2*x1 + 1`); it is not CarDekho data and supports no real-world performance claims.

The fixture's deterministic split is train `r1`–`r4`, validation `r5`, and test `r6`. `validate_records` reports all row and field errors with a record ID, field, and reason. It never filters or silently drops records; callers must decide how to handle the returned errors.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r41-t051 -p 'test_*.py'
```

Only Python's standard library is used. Values must be finite real numeric scalars; text, booleans, and array/tensor-like values are invalid.
