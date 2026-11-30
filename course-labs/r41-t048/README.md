# R41-T048: Medical Insurance Costs — Regression Error-Analysis Example

> **Important Notice (Deterministic Formula Verification Fixture)**
> All runs in this directory use a **6-row deterministic formula fixture** (`fixture.csv`: `target = 2 * x1 + 1`) solely for **offline pipeline and error-analysis interface verification**. These synthetic records are **not** observations from a real medical insurance cost dataset and **must not** be cited as evidence of real-world or clinical performance.

## Scope

This scoped component (`course-labs/r41-t048`) implements a deterministic OLS regression baseline and an error-analysis report generator using the **Python 3 standard library only**:

- **Train-only fitting:** `DeterministicLinearRegressor` fits `target = 2.0 * x1 + 1.0` strictly on training IDs `r1..r4`.
- **Error-analysis report (`build_error_analysis_report`):**
  - Flags predictions whose `abs_error > tolerance` (`1e-6`), recording `record_id`, `split`, `expected_value`, `predicted_value`, `residual`, `abs_error`, `reason_category`, and `error_direction`.
  - Excludes correct predictions (`abs_error <= tolerance`) from `error_rows` while counting them in `correct_count`.
  - Enforces exact consistency between detailed `error_rows` and aggregate counts (`error_count == len(error_rows) == sum(counts_by_reason.values()) == sum(counts_by_split.values())`).
- **Testable injected error:** `run_error_analysis_smoke()` injects a deliberate wrong prediction on `r6` (`predicted_value=17.0` vs `expected_value=11.0`, `reason_category="injected_wrong_prediction"`) alongside the unperturbed clean baseline (`error_count=0`).

## Data Contract (`fixture.csv`)

Columns: `record_id, x1, x2, target, data_origin`

- `record_id`: Stable unique identifier (`r1` .. `r6`).
- `x1`: Synthetic numeric feature `[0, 1, 2, 3, 4, 5]`.
- `x2`: Constant synthetic feature `1`.
- `target`: Deterministic linear target `2 * x1 + 1` (`[1, 3, 5, 7, 9, 11]`).
- `data_origin`: Explicit provenance tag (`deterministic_formula_fixture`).

### Fixed Split Assignment

| Split | Record IDs | `x1` | `target` |
|---|---|---|---|
| `train` | `r1, r2, r3, r4` | `[0, 1, 2, 3]` | `[1, 3, 5, 7]` |
| `validation` | `r5` | `[4]` | `[9]` |
| `test` | `r6` | `[5]` | `[11]` |

## Prerequisites & Runtime

- Python 3 (`>= 3.10`; verified on Python `3.14.7`).
- Zero third-party Python packages are required (`pipeline.py` and `test_pipeline.py` use the Python standard library only). See repository root [`requirements.txt`](../../requirements.txt) for repository-wide packages if using a shared virtual environment.

## Running the Pipeline & Checks

From the repository root:

```bash
# Run automated unit tests (offline, CPU-only)
python3 -m unittest discover -s course-labs/r41-t048 -p "test_*.py" -v

# Inspect structured JSON clean & injected error-analysis reports
python3 course-labs/r41-t048/pipeline.py

# Verify non-zero exit when an expected result fails deliberately
R41_T048_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t048 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- **Limits:** A 6-row noise-free synthetic formula (`target = 2 * x1 + 1`) verifies split separation, error-row filtering, reason categorization, and aggregate-to-row count invariants only.
- **Real-data extension requirements (not included here):** Any future extension using the real *Medical Cost Personal Datasets (Insurance)* dataset must separately document:
  1. **Source & citation:** Brett Lantz, *Machine Learning with R* (`insurance.csv`, 1,338 rows).
  2. **License & terms:** Open Database License / public educational dataset terms (verify before redistribution).
  3. **Access requirements:** Explicit download/checksum script outside offline smoke tests (never silently substituted for synthetic fixtures).
  4. **Split design:** Leakage-free stratified/grouped train/validation/test split by policyholder prior to encoding categorical features (`sex`, `smoker`, `region`) or scaling.
