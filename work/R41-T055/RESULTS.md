# R41-T055 verification record

**Input:** `inputs.json` records the six stable-ID synthetic points, train/validation/test assignment, and fixed centroids.

**Expected:** Scaler means `(1.5, 1.5)`, population scales `(sqrt(4.25), sqrt(4.25))`, transformed shape `(6, 2)` with float64 values, and centroid assignments `[0,0,0,1,1,1]`. Held-out points cannot enter the fit ID set or affect fitted features.

**Actual:** Passed all 7 tests. Fitted means `(1.5, 1.5)`, scales `(2.0615528128088303, 2.0615528128088303)`, and output shape/dtype `(6, 2)`/`float64`; first transformed point was `(-0.7276068751089989, -0.7276068751089989)`. Fixed-centroid assignments were `(0, 0, 0, 1, 1, 1)`. Fit rejected a held-out ID and ignored invalid held-out features. The check reports `Ran 7 tests` and exits successfully.

**Tool versions:** Python 3.15.2 (CPython), standard-library `unittest` and `array`; macOS 27.2.1 arm64. No third-party packages.
