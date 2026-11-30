# R41-T058: Online Retail – RFM Clustering (Error-Analysis Report)

> **Synthetic Verification Notice:** All results here use a synthetic 6-point pipeline verification fixture (`fixture.json`) and **must not** be interpreted as evidence of real-world, clinical, or Online Retail dataset performance.

## Purpose

Generates and tests a deterministic error-analysis report for nearest-centroid clustering on a 6-point synthetic RFM fixture, including one deliberately injected wrong prediction (`p3`) to verify error surfacing and aggregate-count consistency.

## Data Contract & Fixed Centroids

- **Schema:** `(record_id, x1, x2)`
- **Fixture:** Six points `p1..p6` at `(0,0), (0,1), (1,0), (5,5), (5,6), (6,5)`.
- **Fixed centroids:** `0 -> (0, 0)`, `1 -> (5, 5)`, yielding nearest-centroid assignments `[0, 0, 0, 1, 1, 1]`.
- **Explicit split separation:** `train: [p1, p4]`, `validation: [p2, p5]`, `test: [p3, p6]`.

## Error-Analysis Contract

- Detailed `error_rows` contain `record_id`, `expected_value`, `predicted_value`, and `reason_category`.
- Correct predictions are excluded from `error_rows`.
- In the injected test case, `p3` (`expected=0`, `predicted=1`) is reported with `error_count = 1`, `correct_count = 5`, and `counts_by_reason` summing to `error_count`.

## Limits & Optional Real-Data Extension

- Operates on fixed centroids and a 6-point synthetic fixture for reporting-interface verification only.
- **Optional real-data extension:** If extending to the UCI Online Retail dataset (`https://archive.ics.uci.edu/dataset/352/online+retail`, CC BY 4.0 licence, public download without credentials), separately document invoice/customer aggregation into Recency-Frequency-Monetary features, outlier filtering, and customer-level train/validation/test separation.

## Verification

```bash
python3 -m unittest discover -s course-labs/r41-t058 -p "test_*.py"
python3 course-labs/r41-t058/run_check.py
```

Evidence outputs are saved in `work/R41-T058/`.
