# R41-T059: Melbourne Daily Min Temperatures – Forecasting (Interface Robustness)

> **Synthetic Verification Notice:** All results here use a synthetic 10-day pipeline verification fixture (`fixture.json`) and **must not** be interpreted as evidence of real-world, clinical, or Melbourne Daily Minimum Temperatures dataset performance.

## Purpose

Tests a stated interface robustness property for chronological time-series forecasting:
1. **Valid transformation:** When records arrive in a scrambled delivery order with intact `record_id` and `timestamp`, canonical ID/timestamp alignment restores chronological order (never randomizing time order) and produces identical forecasts.
2. **Unsupported inputs:** Missing fields, non-numeric/unseen string tokens, duplicate IDs, and shape mismatches are rejected with `ValueError`.
3. **Scope limit:** This test verifies only the stated alignment and validation contract; it does **not** claim broad adversarial robustness.

## Data Contract & Chronological Split

- **Schema:** `(record_id, timestamp, value)`
- **Fixture:** 10 consecutive daily observations (`d1`..`d10`, values `[10, 12, 11, 13, 15, 14, 16, 18, 17, 19]`).
- **Chronological split (no shuffling):** `train: d1..d6`, `validation: d7..d8`, `test: d9..d10`.

## Limits & Optional Real-Data Extension

- Uses a deterministic linear drift baseline on a 10-day synthetic series purely for interface verification.
- **Optional real-data extension:** If extending to the Melbourne Daily Minimum Temperatures dataset (Australian Bureau of Meteorology / public educational mirrors, attribution required, no credentials needed), separately document leap-day handling, unit normalization (°C), and rolling-origin evaluation splits.

## Verification

```bash
python3 -m unittest discover -s course-labs/r41-t059 -p "test_*.py"
python3 course-labs/r41-t059/run_check.py
```

Evidence outputs are saved in `work/R41-T059/`.
