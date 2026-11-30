# R41-T050: Indian Rainfall — EDA Saved Time-Series Pipeline Interface

> **Important Notice (Deterministic Synthetic Verification Fixture)**
> All runs in this directory use a **10-row consecutive daily synthetic fixture** (`fixture.csv`, IDs `d1..d10`, values `[10, 12, 11, 13, 15, 14, 16, 18, 17, 19]`) solely for **offline saved-pipeline interface verification**. These synthetic records are **not** observations from the real Indian rainfall dataset (1901–2015) and **must not** be cited as evidence of real-world or clinical performance.

## Scope & Saved-Pipeline Contract

This scoped component (`course-labs/r41-t050`) implements a save/reload time-series pipeline interface using the **Python 3 standard library only**:

- **Serialization format:** Validated **JSON** (`artifact_format = "json"`, `schema_version = "1.0.0"`). Pickle/binary extensions (`.pkl`, `.pickle`, `.sav`, `.joblib`, `.dill`) and pickle binary signatures (`0x80...`) are explicitly rejected with `UnsafeSerializationError`.
- **Standalone inference:** Reloading via `SavedTimeSeriesPipeline.load(path)` restores `anchor_timestamp`, `day_index_mean`, `day_index_std`, `slope_std`, and `intercept` without needing training data or credentials at inference time.
- **Before/after equivalence:** Predictions on `validation` (`d7..d8`) and `test` (`d9..d10`) before saving vs. after reloading match with `max_before_after_diff = 0.0` (within `PREDICTION_TOLERANCE = 1e-12`).
- **Schema & version validation:**
  - `SchemaVersionError` on unsupported or mismatched `schema_version`
  - `ArtifactSchemaError` on missing artifact sections/parameters or unsupported file extensions
  - `InputSchemaError` on missing `record_id`/`timestamp`, invalid ISO `YYYY-MM-DD` timestamps, duplicate IDs, or non-increasing inference timestamps
  - `SplitOrderError` on shuffled or non-consecutive training/fixture observations

## Data Contract (`fixture.csv`)

Columns: `record_id, timestamp, value, data_origin`

- `record_id`: Stable sequential ID (`d1` .. `d10`).
- `timestamp`: Consecutive daily ISO dates (`2026-01-01` .. `2026-01-10`).
- `value`: Synthetic numeric series `[10, 12, 11, 13, 15, 14, 16, 18, 17, 19]`.
- `data_origin`: Explicit provenance tag (`deterministic_synthetic_fixture`).

### Fixed Chronological Split (No Shuffling)

| Split | Record IDs | Timestamps | Values |
|---|---|---|---|
| `train` | `d1 .. d6` (first 6) | `2026-01-01 .. 2026-01-06` | `[10, 12, 11, 13, 15, 14]` |
| `validation` | `d7, d8` (next 2) | `2026-01-07 .. 2026-01-08` | `[16, 18]` |
| `test` | `d9, d10` (final 2) | `2026-01-09 .. 2026-01-10` | `[17, 19]` |

## Prerequisites & Runtime

- Python 3 (`>= 3.10`; verified on Python `3.14.7`).
- Zero third-party Python packages are required (`pipeline.py` and `test_pipeline.py` use the Python standard library only). See [`Rainfall_Trend_Analysis_and_Forecasting/requirements.txt`](../../Rainfall_Trend_Analysis_and_Forecasting/requirements.txt) for the full upstream notebook dependencies (`pandas`, `numpy`, `plotly`, `scikit-learn`, `scipy`, `prophet`, `gdown`).

## Running the Pipeline & Checks

From the repository root:

```bash
# Run automated unit tests (offline, CPU-only)
python3 -m unittest discover -s course-labs/r41-t050 -p "test_*.py" -v

# Inspect structured JSON save/reload smoke output
python3 course-labs/r41-t050/pipeline.py

# Verify non-zero exit when an expected result fails deliberately
R41_T050_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t050 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- **Limits:** The 10-row synthetic daily series verifies JSON configuration/parameter persistence, standalone inference without training data, and schema/version error handling only. A linear day-index trend does not capture Indian monsoon seasonality, regional subdivisions, or extreme flood/drought anomalies.
- **Real-data extension requirements (not included here):** Any future extension using the real Indian rainfall dataset ([`Rainfall_Trend_Analysis_and_Forecasting/`](../../Rainfall_Trend_Analysis_and_Forecasting)) must separately document:
  1. **Source & citation:** India Meteorological Department (IMD) sub-divisional monthly/annual rainfall records (`1901–2015`, as referenced in `Rainfall_Trend_Analysis_and_Forecasting/README.md`).
  2. **License & terms:** Government of India / Open Government Data (OGD) / dataset-specific redistribution terms (verify before bundling raw CSVs).
  3. **Access requirements:** Explicit download/checksum verification step outside offline unit tests (never silently substituted for synthetic fixtures).
  4. **Split design:** Strict chronological year-ordered train/validation/test cutoffs (for example, `1901–1985` train, `1986–2000` validation, `2001–2015` test) without temporal shuffling or leakage.
