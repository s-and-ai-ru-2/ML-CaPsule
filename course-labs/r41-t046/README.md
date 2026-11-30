# R41-T046: Taiwan Credit Default — Gradient Boosting (Bounded CPU Smoke Run)

> **Important Notice (Synthetic Verification Fixture)**
> All runs in this directory use an **8-row synthetic fixture** (`fixture.csv`) solely for **offline pipeline interface verification**. These records are **not** observations from the real UCI Taiwan Credit Card Default dataset and **must not** be cited as evidence of real-world financial, credit-risk, or clinical performance.

## Scope

This scoped component (`course-labs/r41-t046`) implements a tiny, deterministic, CPU-only binary classification smoke pipeline and unit test suite:

- **Sample cap:** `<= 32` samples (`8` synthetic rows in `fixture.csv`).
- **Step cap:** `<= 20` boosting update steps (`n_steps=5` by default, depth-1 decision stumps trained with binary logistic loss).
- **Fixed seed:** `seed=42`.
- **Offline & dependency-light:** Uses **Python 3 standard library only** (no GPU, network access, credentials, or external dataset download).
- **Naive baseline labelling:** Includes `ConstantBaselineClassifier` explicitly marked with `is_constant_naive_baseline = True` alongside `GradientBoostingSmokeClassifier` (`is_constant_naive_baseline = False`).

## Data Contract (`fixture.csv`)

Columns: `record_id, group_id, x1, x2, label, data_origin`

- `record_id`: Stable unique identifier (`rec-00` .. `rec-07`).
- `group_id`: Stable grouping identifier (`grp-0` .. `grp-3`), pairing one negative and one positive row per group.
- `x1`: Synthetic numeric feature `[0, 1, 2, 3, 4, 5, 6, 7]`.
- `x2`: Constant synthetic feature `1`.
- `label`: Binary synthetic target `[0, 0, 0, 0, 1, 1, 1, 1]`.
- `data_origin`: Explicit provenance tag (`synthetic_smoke_fixture`).

### Fixed Stratified Group-Disjoint Split

| Split | Groups | Record IDs | Labels |
|---|---|---|---|
| `train` | `grp-0`, `grp-1` | `rec-00, rec-01, rec-04, rec-05` | `[0, 0, 1, 1]` |
| `validation` | `grp-2` | `rec-02, rec-06` | `[0, 1]` |
| `test` | `grp-3` | `rec-03, rec-07` | `[0, 1]` |

## Prerequisites & Runtime

- Python 3 (`>= 3.10`; verified on Python `3.14.7`).
- Zero third-party Python packages are required by `pipeline.py` or `test_pipeline.py` (standard library only). If running in a virtual environment with repository-wide packages installed, see the repository root [`requirements.txt`](../../requirements.txt).

## Running the Smoke Pipeline and Checks

From the repository root:

```bash
# Run automated unit tests (offline, CPU-only)
python3 -m unittest discover -s course-labs/r41-t046 -p "test_*.py" -v

# Inspect structured JSON output from the smoke pipeline
python3 course-labs/r41-t046/pipeline.py

# Verify non-zero exit when an expected result fails deliberately
R41_T046_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t046 -p "test_*.py"
```

## Limits & Optional Real-Data Extension

- **Limits:** An 8-row, 2-feature synthetic fixture with 5 depth-1 stumps tests only data loading, split isolation, bounded training steps, finite log-loss/probabilities, prediction shapes, and error handling.
- **Real-data extension requirements (not included here):** Any future extension using the real *Default of Credit Card Clients* (Taiwan) dataset must separately document:
  1. **Source & citation:** UCI Machine Learning Repository (ID 350, Yeh & Lien, 2009).
  2. **License & terms:** CC BY 4.0 (verify dataset terms before redistribution).
  3. **Access requirements:** Explicit download/checksum script outside CI smoke checks (never silently substituted for synthetic fixtures).
  4. **Split design:** Leakage-free stratified train/validation/test partitioning at the client/account level prior to scaling or feature selection.
