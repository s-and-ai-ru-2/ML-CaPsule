# R41-T057: Bike-Sharing Demand – Regression (Serializable Configuration)

> **Synthetic Verification Notice:** All results here use a synthetic 10-day pipeline verification fixture (`fixture.json`) and **must not** be interpreted as evidence of real-world, clinical, or Bike Sharing Demand dataset performance.

## Purpose

Defines and validates a deterministic JSON-serializable configuration (`config.json`) for time-series regression, ensuring strict rejection of unknown/contradictory settings and exact reproducibility after save/reload.

## Data Contract & Chronological Split

- **Schema:** `(record_id, timestamp, value)`
- **Fixture:** 10 consecutive daily observations (`d1`..`d10`, `2026-01-01`..`2026-01-10`) with values `[10, 12, 11, 13, 15, 14, 16, 18, 17, 19]`.
- **Chronological split (no shuffling):**
  - `train`: `d1`..`d6`
  - `validation`: `d7`, `d8`
  - `test`: `d9`, `d10`

## Configuration Contract

`config.json` specifies `seed`, `schema_version` (`"1.0.0"`), `feature_ordering` (`["time_index", "lag_1"]`), `split_ids`, and `algorithm_settings` (`shuffle: false`). Any unknown field, `shuffle: true`, version mismatch, overlapping/reordered split IDs, or incompatible input shape raises `ValueError`.

## Limits & Optional Real-Data Extension

- Covers only the bounded 10-point synthetic interface and OLS lag-1 baseline; not a forecast benchmark.
- **Optional real-data extension:** If extending to the UCI/Kaggle Bike Sharing Demand dataset (`https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset`, CC BY 4.0 licence, no credentials required at UCI), separately record hourly/daily aggregation, calendar/weather covariates, and forward-chaining time-based split boundaries.

## Verification

```bash
python3 -m unittest discover -s course-labs/r41-t057 -p "test_*.py"
python3 course-labs/r41-t057/run_check.py
```

Evidence outputs are saved in `work/R41-T057/`.
