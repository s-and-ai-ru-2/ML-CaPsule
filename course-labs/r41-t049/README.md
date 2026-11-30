# R41-T049: Avocado Prices — Regression Input Perturbation & Robustness Fixture

> **Important Notice (Deterministic Formula Verification Fixture)**
> All runs in this directory use a **6-row deterministic formula fixture** (`fixture.csv`: `target = 2 * x1 + 1`) solely for **offline pipeline interface and perturbation verification**. These synthetic records are **not** observations from a real avocado prices dataset and **must not** be cited as evidence of real-world or clinical performance.

## Scope & Robustness Boundary

This scoped component (`course-labs/r41-t049`) tests a bounded set of input perturbations on a deterministic OLS regression interface using the **Python 3 standard library only**:

- **Valid perturbation (order invariance with ID alignment):** Permuting the physical row order of records (`permute_record_order(..., seed=42)`) while keeping stable `record_id` values (`r1..r6`) and fixed chronological splits (`train: r1..r4`, `validation: r5`, `test: r6`) preserves the exact fitted parameters (`slope=2.0`, `intercept=1.0`) and ID-aligned predictions (`max_id_aligned_prediction_diff = 0.0`).
- **Time-order protection:** Randomizing chronological split boundaries (e.g., placing `r6` in `train` and `r4` in `test`) raises `TemporalOrderError`.
- **Rejected unsupported inputs:**
  - Missing required field (`MissingFieldError`)
  - Incompatible feature vector shape (`ShapeMismatchError`)
  - Unseen non-numeric token in a numeric column (`InvalidFeatureValueError`)
- **Explicit non-claim:** Passing these checks demonstrates **ID-aligned record-order invariance and malformed-input rejection only**; it does **not** claim broad adversarial robustness.

## Data Contract (`fixture.csv`)

Columns: `record_id, x1, x2, target, data_origin`

- `record_id`: Stable chronological unique identifier (`r1` .. `r6`).
- `x1`: Synthetic numeric feature `[0, 1, 2, 3, 4, 5]`.
- `x2`: Constant synthetic feature `1`.
- `target`: Deterministic linear target `2 * x1 + 1` (`[1, 3, 5, 7, 9, 11]`).
- `data_origin`: Explicit provenance tag (`deterministic_formula_fixture`).

### Fixed Chronological Split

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
python3 -m unittest discover -s course-labs/r41-t049 -p "test_*.py" -v

# Inspect structured JSON perturbation & rejection probes
python3 course-labs/r41-t049/pipeline.py

# Verify non-zero exit when an expected result fails deliberately
R41_T049_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t049 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- **Limits:** A 6-row synthetic linear fixture (`target = 2 * x1 + 1`) verifies row-order permutation invariance with ID alignment, temporal split enforcement, and malformed-input rejection only.
- **Real-data extension requirements (not included here):** Any future extension using the real *Avocado Prices* dataset must separately document:
  1. **Source & citation:** Hass Avocado Board / Kaggle *Avocado Prices* (`avocado.csv`, 2015–2018 weekly retail scans).
  2. **License & terms:** Database Contents License (DbCL) v1.0 / public dataset terms (verify before redistribution).
  3. **Access requirements:** Explicit download/checksum script outside offline smoke tests (never silently substituted for synthetic fixtures).
  4. **Split design:** Strict chronological train/validation/test split ordered by `Date` (per `region` and `type`) without shuffling across time boundaries.
