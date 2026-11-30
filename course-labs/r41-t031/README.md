# R41-T031: Schema Validation & Bounded PCA Projection (`sklearn digits – PCA + SVM`)

> **Pipeline Verification Disclaimer:** All fixtures and datasets executed in this module are **explicitly synthetic** (`data_origin="synthetic"`, `pipeline_verification_only=true`). Results reported here verify schema validation, 1D PCA projection/reconstruction math, and leak-free train/validation/test separation only—they are **not** substitutes for `sklearn.datasets.load_digits` and **not** evidence of real-world or clinical performance.

## Scope & Pinned Repository Context

This bounded lab module implements the schema validation and 2D-to-1D PCA projection/reconstruction verification component for the `sklearn digits – PCA + SVM` section in `ML-CaPsule`:

- Repository layout & conventions: [`README.md`](../../README.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md)
- Related 2D PCA projection notebook: [`Basics of ML and DL/ML/PCA/PCA-2D.ipynb`](../../Basics%20of%20ML%20and%20DL/ML/PCA/PCA-2D.ipynb)
- Related `load_digits` + PCA notebook: [`Basics of ML and DL/ML/t-SNE/tsne_visualization.ipynb`](../../Basics%20of%20ML%20and%20DL/ML/t-SNE/tsne_visualization.ipynb)
- Related linear SVM notebooks: [`Basics of ML and DL/ML/SVM/SVM-Iris.ipynb`](../../Basics%20of%20ML%20and%20DL/ML/SVM/SVM-Iris.ipynb), [`Basics of ML and DL/ML/SVM/SVM_Dummy_Data_analysis.ipynb`](../../Basics%20of%20ML%20and%20DL/ML/SVM/SVM_Dummy_Data_analysis.ipynb)

This assignment is intentionally bounded to the input schema validator, the centered collinear 4-point PCA projection/reconstruction fixture, and a small CPU-only synthetic PCA + Linear SVM split-separation check using pure Python standard library (`math`, `random`, `json`, `unittest`), requiring zero third-party packages.

## Data Contract (`record_id`, `x1`, `x2`)

Implemented in [`schema_validator.py`](schema_validator.py) (`validate_projection_records`, `require_valid_projection_records`):

| Field | Required | Contract | Rejected Examples |
|---|---|---|---|
| `record_id` | Yes | Unique non-empty UTF-8 `str` without leading/trailing whitespace or ASCII control characters | Missing key, `None`, `""`, `"   "`, `"bad\nid"`, `101`, `True`, `[1]`, duplicate ID |
| `x1` | Yes | Finite 0-D real scalar (`int` or `float`, excluding `bool`) | Missing key, `None`, `True`/`False`, `NaN`, `+/-Inf`, `complex`, `"1.5"`, `"abc"`, `[1.0, 2.0]`, tensor/array objects |
| `x2` | Yes | Finite 0-D real scalar (`int` or `float`, excluding `bool`) | Same as `x1` |

### No-Silent-Drop Guarantee

- Every input record is evaluated across all fields (`record_id`, `x1`, `x2`, plus unexpected keys when `strict_fields=True`).
- Every failure records `record_index`, `record_id` (`None` / `<missing>` if absent), `field`, and `reason` inside `ValidationReport.failures` and `ValidationReport.rejected_records`.
- Invariant enforced: `valid_count + rejected_count == total_records`.
- Pipeline entry points call `require_valid_projection_records(...)`, which raises `SchemaValidationError` rather than dropping bad rows and continuing.

## Literal Synthetic Fixture & Collinear PCA Verification

Stored in [`fixtures/collinear_fixture.json`](fixtures/collinear_fixture.json) and executed by [`pca_svm_pipeline.py`](pca_svm_pipeline.py):

- **Points:** `(-2, -2)`, `(-1, -1)`, `(1, 1)`, `(2, 2)` (`record_id`: `collinear-01` .. `collinear-04`)
- **Centering:** sample mean is `[0.0, 0.0]`
- **Learned 1D principal component:** `[0.7071067811865476, 0.7071067811865475]` matching `+/-(1, 1)/sqrt(2)` up to sign (`min_distance_up_to_sign = 1.110e-16`, `explained_variance_ratio_1d = 1.0`)
- **Reconstruction within tolerance (`1e-9`):**
  - Learned sign `+`: max absolute coordinate error `4.441e-16`, RMSE `2.483e-16`
  - Reversed sign `-`: projections negate, reconstruction max absolute coordinate error remains `4.441e-16`

## Bounded Synthetic PCA + SVM Pipeline (Train / Validation / Test Separation)

Executed deterministically with `seed=42` (`generate_synthetic_pca_svm_splits` and `run_synthetic_pca_svm_pipeline` in [`pca_svm_pipeline.py`](pca_svm_pipeline.py)):

1. **Disjoint splits (`24 train` / `12 validation` / `12 test`):** Verified pairwise disjoint `record_id` sets (`syn-train-*`, `syn-val-*`, `syn-test-*`).
2. **Schema validation:** All three splits pass `require_valid_projection_records`.
3. **Train-only PCA fit:** `PurePythonPCA(n_components=1)` fits mean and unit component strictly on `train` (`pca_fit_scope="train_only"`), then transforms `train`, `validation`, and `test`.
4. **Validation-only model selection:** `PurePythonLinearSVM` evaluates `C in (0.01, 0.1, 1.0, 10.0)` on `validation` and selects `selected_C = 0.01` without inspecting `test`.
5. **Single held-out test check:** Evaluates once on `test` (`train_accuracy = 1.0`, `validation_accuracy = 1.0`, `test_accuracy = 1.0`). Again, these metrics verify leak-free pipeline wiring on synthetic 2D clusters only.

## Limits

- Pure-Python stdlib implementation (`PurePythonPCA`, `PurePythonLinearSVM`) targets small bounded CPU-only verification data rather than large high-dimensional matrices.
- Input schema `(record_id, x1, x2)` enforces 2D scalar projection records; higher-dimensional digit vectors require extending the schema validator to fixed-length finite numeric vectors.
- Synthetic verification results carry zero real-world, benchmark, or clinical validity.

## Optional Real-Data Extension Contract (`sklearn.datasets.load_digits`)

If extended in a separate environment with `scikit-learn` and `numpy` installed, any evaluation on the real `digits` dataset must record the following separately from synthetic results:

- **Source:** `sklearn.datasets.load_digits` (UCI Optical Recognition of Handwritten Digits dataset, E. Alpaydin & C. Kaynak, 1998; 1,797 grayscale `8x8` digit images flattened to 64 features across classes `0–9`).
- **Licence:** `scikit-learn` dataset loader is BSD-3-Clause; underlying UCI dataset is licensed under CC BY 4.0.
- **Access Requirements:** Bundled locally inside the `scikit-learn` Python package; works offline once `scikit-learn` is installed, with no API keys or external downloads required.
- **Split Design:** Use a deterministic stratified 3-way split (e.g., 60% train / 20% validation / 20% test with `stratify=y, random_state=42`). Fit `StandardScaler` and `PCA(n_components=...)` strictly on `train`, tune `(n_components, C, gamma)` for `SVC` strictly on `validation`, and evaluate the chosen pipeline once on held-out `test`, validating every sample ID and 64-feature vector before projection.

## Running the Offline Checks

Run the unit test suite (`15` tests):

```bash
python3 -m unittest discover -s course-labs/r41-t031 -p "test_*.py" -v
```

Run the bounded check runner and verify deliberate mismatch fails non-zero:

```bash
python3 course-labs/r41-t031/run_checks.py --evidence-dir work/R41-T031
python3 course-labs/r41-t031/run_checks.py --simulate-expected-mismatch
```
