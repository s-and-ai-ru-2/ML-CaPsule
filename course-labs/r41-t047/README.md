# R41-T047: Breast Cancer Wisconsin — Feature Selection (Configuration Reproducibility)

> **Important Notice (Synthetic Verification Fixture)**
> All runs in this directory use an **8-row synthetic fixture** (`fixture.csv`) solely for **offline pipeline and configuration reproducibility verification**. These records are **not** observations from the real UCI Breast Cancer Wisconsin (Diagnostic) dataset and **must not** be cited as evidence of real-world or clinical performance.

## Scope

This scoped component (`course-labs/r41-t047`) implements a serializable, strictly validated JSON configuration contract (`config.json`) and a deterministic feature-selection smoke pipeline (`pipeline.py`) using the **Python 3 standard library only**:

- **Serializable configuration (`config.json`):** Records `schema_version` (`1.0.0`), `seed` (`42`), `feature_ordering` (`["x1", "x2"]`), explicit group-disjoint `split_ids`, `algorithm_settings` (`selection_method`, `top_k`, `min_variance`, `classifier_kind`, `probability_threshold`), `data_origin`, `claim_scope`, and `environment_versions`.
- **Strict validation:**
  - Unknown top-level or nested configuration fields and unsupported `schema_version` values raise `ConfigurationError`.
  - Contradictory settings (`top_k > len(feature_ordering)`, duplicate/unknown features, negative `seed`, overlapping `split_ids` across splits, or `min_variance` eliminating too many features for `top_k`) raise `ConfigurationError`.
  - Incompatible input shapes (wrong feature vector width or missing CSV columns, or `> 32` rows) raise `InputShapeError`.
- **Train-only feature selection:** Computes feature variance and absolute correlation strictly on `train` rows, filters constant `x2` (`variance=0.0`), selects `["x1"]` (`top_k=1`), and fits `nearest_centroid_selected` strictly on `train`.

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
- Zero third-party Python packages are required (`pipeline.py` and `test_pipeline.py` use the Python standard library only). See repository root [`requirements.txt`](../../requirements.txt) for repository-wide packages if using a shared virtual environment.

## Running the Pipeline & Checks

From the repository root:

```bash
# Run automated unit tests (offline, CPU-only)
python3 -m unittest discover -s course-labs/r41-t047 -p "test_*.py" -v

# Execute the pipeline from the serialized configuration
python3 course-labs/r41-t047/pipeline.py

# Verify non-zero exit on a deliberate assertion mismatch
R41_T047_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t047 -p "test_*.py"
```

## Limits & Optional Real-Data Extension

- **Limits:** An 8-row, 2-feature synthetic fixture verifies configuration serialization, schema/contradiction rejection, shape enforcement, split isolation, and deterministic feature selection only.
- **Real-data extension requirements (not included here):** Any future extension using the real *Breast Cancer Wisconsin (Diagnostic)* dataset must separately document:
  1. **Source & citation:** UCI Machine Learning Repository (ID 17, Wolberg et al., 1995) / `sklearn.datasets.load_breast_cancer`.
  2. **License & terms:** CC BY 4.0 (verify dataset terms before redistribution).
  3. **Access requirements:** Explicit loader/checksum script outside offline smoke tests (never silently substituted for synthetic fixtures).
  4. **Split design:** Leakage-free stratified train/validation/test partitioning at the patient/biopsy level prior to variance filtering, correlation ranking, or scaling.
