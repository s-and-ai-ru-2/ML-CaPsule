# R41-T035: Explicit Train-Only Preprocessing Contract (`World happiness report – EDA + regression`)

> **Pipeline Verification Disclaimer:** All fixtures executed in this module are **explicitly synthetic** (`data_origin="synthetic"`, `fixture_label="deterministic_formula_fixture"`, `pipeline_verification_only=true`). Results reported here verify train-only missing-value imputation, feature scaling, dtype/shape preservation, and contamination rejection only—they are **not** substitutes for the World Happiness Report dataset and **not** evidence of real-world or clinical performance.

## Scope & Pinned Repository Context

This bounded lab module implements an explicit, leakage-proof preprocessing contract for the `World happiness report – EDA + regression` section in `ML-CaPsule`:

- Repository layout & conventions: [`README.md`](../../README.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md)
- Related Happiness / Regression resources: [`README.md` Dataset Resources](../../README.md#L267), [`COVID_19-DATA-ANALYSIS/worldwide_happiness_report.csv`](../../COVID_19-DATA-ANALYSIS/worldwide_happiness_report.csv), [`Basics of the Python/ML Basics Models/1_OpenSource_Linear_Regression.ipynb`](../../Basics%20of%20the%20Python/ML%20Basics%20Models/1_OpenSource_Linear_Regression.ipynb)

This assignment runs offline on CPU using pure Python standard library (`json`, `math`, `types`, `unittest`), requiring zero third-party packages.

## Preprocessing Contract (`ExplicitNumericPreprocessor`)

Implemented in [`pipeline.py`](pipeline.py):

1. **Train-Only Parameter Fitting:** `fit()` computes imputation means (`impute_means_`) and standardization parameters (`scale_means_`, `scale_stds_`, with `scale=1.0` for constant features like `x2=1`) exclusively from training records (`r1..r4`).
2. **Read-Only Public `transform()` Interface:** `transform()` returns an immutable `TransformedBatch` preserving `feature_order = ("x1", "x2")`, `dtype = "float64"`, and `shape = (N, 2)`. Calling `transform()` on held-out records never modifies fitted parameters; parameter properties expose read-only `MappingProxyType` views.
3. **Deliberate Contamination Rejection:** Passing held-out `validation`/`test` IDs or `split`-tagged held-out records into `fit()` raises `PreprocessingContaminationError`.

## Deterministic Formula Fixture Verification

Stored in [`fixtures/deterministic_formula_fixture.json`](fixtures/deterministic_formula_fixture.json):

- Six rows: `x1 = [0, 1, 2, 3, 4, 5]`, `x2 = 1`, `target = 2*x1 + 1`; `train = r1..r4`, `validation = r5`, `test = r6`.
- Fitted on `r1..r4`: `mean(x1) = 1.5`, `std(x1) = sqrt(1.25) ≈ 1.118033988749895`, `mean(x2) = 1.0`, `scale(x2) = 1.0`.
- Transformed shapes: `train (4, 2)`, `validation (1, 2)`, `test (1, 2)`, all `float64` in order `("x1", "x2")`.
- Held-out `validation` (`r5`): `z1 = 2.5 / sqrt(1.25) ≈ 2.23606797749979, z2 = 0.0`; `test` (`r6`): `z1 = 3.5 / sqrt(1.25) ≈ 3.1304951684997055, z2 = 0.0`.
- Train-only linear fit on scaled features achieves `MAE = 0.0` on both `r5` and `r6`.

## Limits

- Only numeric scalar features `("x1", "x2")` are handled; categorical columns (such as `Country` or `Region` in real happiness tables) require an explicit train-only encoder contract.
- Synthetic verification checks preprocessing isolation and numeric invariants only and carries zero real-world validity.

## Optional Real-Data Extension Contract (World Happiness Report)

If extended in a separate environment on the World Happiness Report dataset:

- **Source:** Sustainable Development Solutions Network (SDSN) / Kaggle *World Happiness Report* (`2015–2019` country-level happiness scores and socioeconomic indicators).
- **Licence:** CC0 1.0 Universal (Public Domain Dedication on Kaggle; cite SDSN *World Happiness Report*).
- **Access Requirements:** Local CSV download (`worldwide_happiness_report.csv` / Kaggle archive); works offline with no paid API.
- **Split Design:** Partition countries (or survey years chronologically) into disjoint `train`/`validation`/`test` splits before EDA summary statistics, missing-value imputation, or scaling; fit `SimpleImputer(strategy="median")` + `StandardScaler()` strictly on `train` inside a `scikit-learn` `Pipeline` so held-out countries never influence feature distributions.

## Running the Offline Checks

```bash
python3 -m unittest discover -s course-labs/r41-t035 -p "test_*.py" -v
python3 course-labs/r41-t035/run_checks.py --evidence-dir work/R41-T035
python3 course-labs/r41-t035/run_checks.py --simulate-expected-mismatch
```
