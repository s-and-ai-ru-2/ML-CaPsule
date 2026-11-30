# R41-T034: Regression Evaluation Metric Verification (`WHO life expectancy – regression`)

> **Pipeline Verification Disclaimer:** All fixtures executed in this module are **explicitly synthetic** (`data_origin="synthetic"`, `fixture_label="deterministic_formula_fixture"`, `pipeline_verification_only=true`). Results reported here verify metric math, independent cross-checking, averaging rules, and zero-denominator behavior only—they are **not** substitutes for the WHO Life Expectancy dataset and **not** evidence of real-world or clinical performance.

## Scope & Pinned Repository Context

This bounded lab module implements and independently cross-checks the regression evaluation metrics for the `WHO life expectancy – regression` section in `ML-CaPsule`:

- Repository layout & conventions: [`README.md`](../../README.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md)
- Related regression notebooks: [`Basics of ML and DL/ML/LinearRegression_for_2-D_data.ipynb`](../../Basics%20of%20ML%20and%20DL/ML/LinearRegression_for_2-D_data.ipynb), [`Basics of the Python/ML Basics Models/1_OpenSource_Linear_Regression.ipynb`](../../Basics%20of%20the%20Python/ML%20Basics%20Models/1_OpenSource_Linear_Regression.ipynb)

This assignment runs offline on CPU using pure Python standard library (`fractions`, `json`, `math`, `statistics`, `unittest`), requiring zero third-party packages.

## Metric Contract: Averaging & Zero-Denominator Rules

Implemented in [`pipeline.py`](pipeline.py):

1. **Concrete Regression Metric Anchor:** `truth = [1, 2, 3]`, `prediction = [1, 3, 2]` yields `MAE = 2/3` (`0.6666666666666666`), independently cross-checked via `statistics.fmean` and exact `fractions.Fraction`.
2. **Averaging Semantics:**
   - **Micro-averaging (`micro_mae`):** Sums absolute errors across all evaluation samples and divides by total sample count `N`.
   - **Macro-averaging (`macro_mae`):** Computes the unweighted arithmetic mean of per-split/per-group MAE values (`micro != macro` when group sizes differ).
3. **Zero-Denominator Policies:**
   - **Empty inputs (`N = 0`):** Always raises `MetricContractError` (never returns `0.0` or `NaN`).
   - **$R^2$ when $SS_{\text{tot}} = 0$** (constant target or single-sample splits like `r5` and `r6`):
     - `zero_denominator="return_none"` (default): returns `(None, "undefined_zero_variance")`.
     - `zero_denominator="raise"`: raises `MetricContractError`.
     - `zero_denominator="sklearn_convention"`: returns `1.0` if $SS_{\text{res}} = 0$ else `0.0`.
   - **MAPE when any `y_true == 0`:** Raises `MetricContractError` under `"raise"` or returns `(None, "undefined_zero_truth")` under `"return_none"`.

## Deterministic Formula Fixture Results (Pipeline Verification)

Stored in [`fixtures/deterministic_formula_fixture.json`](fixtures/deterministic_formula_fixture.json):

- Six rows: `x1 = [0, 1, 2, 3, 4, 5]`, `x2 = 1`, `target = 2*x1 + 1`; `train = r1..r4`, `validation = r5`, `test = r6`.
- Train-only OLS (`w1 = 2.0, w2 = 1.0`): `validation` (`r5`) `MAE = 0.0`, `test` (`r6`) `MAE = 0.0`, single-sample `r2 = None` (`undefined_zero_variance`).
- Train-only baseline (`mean = 4.0`): `train` `MAE = 2.0, R^2 = 0.0`; `validation` (`r5`) `MAE = 5.0`; `test` (`r6`) `MAE = 7.0`.

## Limits

- Evaluated on small noiseless synthetic records only; does not cover weighted sample loss or multi-target regression.
- Synthetic results verify evaluation arithmetic only and carry zero real-world or clinical validity.

## Optional Real-Data Extension Contract (WHO Life Expectancy)

If extended in a separate environment on real WHO Life Expectancy data:

- **Source:** WHO / Kaggle *Life Expectancy (WHO)* dataset (compiled from WHO Global Health Observatory & UN data; country-year panel records).
- **Licence:** CC0 / Public Domain (Kaggle dataset listing; verify underlying WHO terms of use before redistribution).
- **Access Requirements:** Downloadable CSV (`Life Expectancy Data.csv`) for offline use; no paid service required.
- **Split Design:** Use a group-aware (by `Country`) or chronological (by `Year`, e.g., train `<= 2012`, validation `2013`, test `2014–2015`) split so the same country-year trajectories do not leak across splits; fit imputation/scaling on `train` only and report MAE, RMSE, and $R^2$ per split alongside zero-variance guards.

## Running the Offline Checks

```bash
python3 -m unittest discover -s course-labs/r41-t034 -p "test_*.py" -v
python3 course-labs/r41-t034/run_checks.py --evidence-dir work/R41-T034
python3 course-labs/r41-t034/run_checks.py --simulate-expected-mismatch
```
