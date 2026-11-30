# R41-T033: Minimal Regression Baseline Comparison (`Palmer penguins – logistic regression`)

> **Pipeline Verification Disclaimer:** All fixtures executed in this module are **explicitly synthetic** (`data_origin="synthetic"`, `fixture_label="deterministic_formula_fixture"`, `pipeline_verification_only=true`). Results reported here verify train-only baseline estimation and held-out comparison wiring only—they make **no** claim about Palmer Penguins dataset accuracy or real-world/clinical performance.

## Scope & Pinned Repository Context

This bounded lab module implements the minimal honest `TrainingMeanBaseline` comparison for the `Palmer penguins – logistic regression` task specification (explicitly scoped to the regression contract `record_id, x1, x2, target` and deterministic formula fixture in Issue #47):

- Repository layout & conventions: [`README.md`](../../README.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md)
- Related logistic/linear notebooks in repository: [`Basics of ML and DL/ML/LogisticRegression_intution.ipynb`](../../Basics%20of%20ML%20and%20DL/ML/LogisticRegression_intution.ipynb), [`Basics of the Python/ML Basics Models/1_OpenSource_Linear_Regression.ipynb`](../../Basics%20of%20the%20Python/ML%20Basics%20Models/1_OpenSource_Linear_Regression.ipynb)

This assignment runs offline on CPU using pure Python standard library (`json`, `math`, `unittest`), with zero external packages required.

## Data Contract & Explicit Splits

Stored in [`fixtures/deterministic_formula_fixture.json`](fixtures/deterministic_formula_fixture.json):

- **Schema:** `record_id`, `x1`, `x2`, `target`
- **Formula:** `target = 2 * x1 + 1` with `x1 = [0, 1, 2, 3, 4, 5]`, `x2 = 1`
- **Explicit split assignment:**
  - `train`: `r1..r4` (`target = [1, 3, 5, 7]`)
  - `validation`: `r5` (`target = [9]`)
  - `test`: `r6` (`target = [11]`)

## Baseline vs. Train-Fitted Model Results (Synthetic Pipeline Verification)

| Model | Fit Split | Train Parameter(s) | Validation (`r5`) MAE | Test (`r6`) MAE |
|---|---|---|---|---|
| `TrainingMeanBaseline` | `r1..r4` only | `mean = 4.0` | `5.0` | `7.0` |
| `SimpleTrainLinearModel` | `r1..r4` only | `w1 = 2.0, b = 1.0` | `0.0` | `0.0` |

Mutating held-out `r5`/`r6` target values leaves `TrainingMeanBaseline.training_mean_` and `SimpleTrainLinearModel.weights_` strictly unchanged.

## Limits

- The deterministic formula fixture verifies zero-leakage baseline calculation and exact linear fit on 6 noiseless points; it does not evaluate classification boundaries or real biological measurements.
- `SimpleTrainLinearModel` uses 2x2 normal equations and rejects collinear training design matrices.

## Optional Real-Data Extension Contract (Palmer Penguins)

If extended in a separate environment with `pandas`/`scikit-learn` on the Palmer Penguins dataset:

- **Source:** Palmer Station Antarctica LTER *Palmer Penguins* dataset (Gorman, Williams & Fraser, 2014; `palmerpenguins` / `seaborn.load_dataset("penguins")`).
- **Licence:** CC0 1.0 Universal (Public Domain Dedication).
- **Access Requirements:** Bundled in `palmerpenguins` / `seaborn` or downloadable CSV offline; no paid API or credentials required.
- **Split Design:** Use a deterministic stratified 60%/20%/20% `train`/`validation`/`test` split (`random_state=42`) after dropping or imputing missing measurements using train-only statistics; evaluate a majority-class baseline for species classification (or training-mean baseline for body-mass regression) strictly on `train` before comparing any `LogisticRegression` / linear model on `validation` and `test`.

## Running the Offline Checks

```bash
python3 -m unittest discover -s course-labs/r41-t033 -p "test_*.py" -v
python3 course-labs/r41-t033/run_checks.py --evidence-dir work/R41-T033
python3 course-labs/r41-t033/run_checks.py --simulate-expected-mismatch
```
