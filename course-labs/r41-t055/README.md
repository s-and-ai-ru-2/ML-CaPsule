# R41-T055: Fitted preprocessing and clustering

This lab uses six stable-ID synthetic points: `(0,0)`, `(0,1)`, `(1,0)`, `(5,5)`, `(5,6)`, `(6,5)`. The schema is `(record_id, x1, x2)`; the explicit split is train `c1`–`c4`, validation `c5`, and test `c6`. This is not Wholesale customers data and makes no real-world claims.

The standardizer accepts only the fixed training IDs, stores the training means and population standard deviations, and `transform` reuses those parameters. Results are standard-library `array('d')` values with explicit `(rows, 2)` shape. Fixed centroids `(0,0)` and `(5,5)` assign all points to `[0,0,0,1,1,1]`.

Run from the repository root:

```sh
python3 -m unittest discover -s course-labs/r41-t055 -p 'test_*.py'
```

Only Python's standard library is used; scaling and clustering here are deterministic teaching fixtures, not fitted production models.
