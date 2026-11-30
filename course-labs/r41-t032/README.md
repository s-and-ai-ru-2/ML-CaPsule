# R41-T032: Deterministic Split Manifest & Fixed-Centroid Verification (`Seeds (UCI) – k-means`)

> **Pipeline Verification Disclaimer:** All fixtures and datasets executed in this module are **explicitly synthetic** (`data_origin="synthetic"`, `pipeline_verification_only=true`). Results reported here verify split-manifest determinism, group/user/time isolation, and fixed-centroid assignment math only—they are **not** substitutes for the UCI Seeds dataset and **not** evidence of real-world or clinical performance.

## Scope & Pinned Repository Context

This bounded lab module implements a leakage-free deterministic split manifest and fixed-centroid k-means verification component for the `Seeds (UCI) – k-means` section in `ML-CaPsule`:

- Repository layout & conventions: [`README.md`](../../README.md), [`CONTRIBUTING.md`](../../CONTRIBUTING.md)
- Related K-Means clustering projects: [`K Means Clustering`](../../K%20Means%20Clustering/Customer%20Segmentation%20and%20Marketing%20Strategy%20with%20KMeans%20Clustering.ipynb), [`kmeans_vs_spectral_clustering`](../../kmeans_vs_spectral_clustering/kmeans_vs_spectral_clustering.ipynb), [`Basics of the Python/ML Basics Models/8_OpenSource_KMeans_model.ipynb`](../../Basics%20of%20the%20Python/ML%20Basics%20Models/8_OpenSource_KMeans_model.ipynb)

This assignment runs completely offline on CPU using pure Python standard library (`hashlib`, `json`, `math`, `random`, `unittest`), requiring zero third-party packages.

## Data Contract (`record_id`, `x1`, `x2`, optional isolation keys)

Implemented in [`pipeline.py`](pipeline.py):

| Field | Required | Contract |
|---|---|---|
| `record_id` | Yes | Unique non-empty `str` without leading/trailing whitespace |
| `x1`, `x2` | Yes | Finite real scalar (`int` or `float`, excluding `bool`, `NaN`, `+/-Inf`, strings, tensors) |
| `group_id`, `user_id` | Optional | Non-empty `str`; connected components across `group_id`/`user_id` are never split across `train`/`validation`/`test` |
| `timestamp` | Optional | Finite numeric timestamp; chronological splits enforce `max(train) < min(validation)` and `max(validation) < min(test)` |

### Split Manifest & Leakage Guarantees

- **Disjoint record sets:** `train`, `validation`, and `test` record ID lists are written explicitly to the manifest and verified pairwise disjoint (`SplitManifestError` on overlap or omission).
- **Determinism:** Repeated runs with the same records and `seed` produce identical splits and identical `manifest_sha256`.
- **Group/User Isolation:** All records sharing a `group_id` or `user_id` stay together in a single split; cross-split group/user overlap raises `SplitManifestError`.
- **Chronological Ordering:** Time-series manifests slice strictly in sorted timestamp order and reject out-of-order or tied cross-split timestamps.

## Literal Synthetic Fixture & Fixed-Centroid Verification

Stored in [`fixtures/seeds_kmeans_fixture.json`](fixtures/seeds_kmeans_fixture.json):

- **Points:** `(0, 0)`, `(0, 1)`, `(1, 0)`, `(5, 5)`, `(5, 6)`, `(6, 5)` (`seed-01` .. `seed-06`)
- **Fixed centroids:** `[(0, 0), (5, 5)]`
- **Verified nearest-centroid assignments:** `[0, 0, 0, 1, 1, 1]`

## Limits

- Pure-Python `BoundedKMeans` is designed for small CPU-only verification fixtures and does not implement mini-batch or high-dimensional acceleration.
- Synthetic verification checks pipeline contracts only and makes no claim about clustering quality on real agricultural/biological measurements.

## Optional Real-Data Extension Contract (UCI Seeds Dataset)

If extended in a separate environment with `numpy` and `scikit-learn`, any evaluation on the real UCI Seeds dataset must record the following separately from synthetic results:

- **Source:** UCI Machine Learning Repository — *Seeds* dataset (Charytanowicz et al., 2010; 210 wheat kernel samples across 3 varieties with 7 geometric features).
- **Licence:** CC BY 4.0 (UCI Machine Learning Repository).
- **Access Requirements:** Publicly downloadable offline dataset (`seeds_dataset.txt`); no paid service or API key required.
- **Split Design:** Assign stable `record_id` values (`uci-seed-001`..`210`), generate a deterministic stratified 60%/20%/20% `train`/`validation`/`test` manifest (`random_state=42`) before any scaling or centroid fitting, fit `StandardScaler` + `KMeans` strictly on `train`, tune `k`/initialization on `validation`, and evaluate once on `test`.

## Running the Offline Checks

```bash
python3 -m unittest discover -s course-labs/r41-t032 -p "test_*.py" -v
python3 course-labs/r41-t032/run_checks.py --evidence-dir work/R41-T032
python3 course-labs/r41-t032/run_checks.py --simulate-expected-mismatch
```
