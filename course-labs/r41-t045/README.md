# R41-T045: Iris Species — k-NN Preprocessing Contract

**Task:** `R41-T045` · **Task type:** Preprocessing contract · **Scope:** Bounded teaching component (`course-labs/r41-t045`)

> **Verification Notice:** All data in `fixture.json` is a **synthetic eight-row preprocessing fixture** used strictly for **offline CPU-only pipeline verification**. These are **not** observations from the UCI Iris dataset and are **not** evidence of real-world classification performance.

---

## Goal

Enforce a training-only numeric preprocessing contract (`NumericPreprocessor`) with explicit feature-order validation, label-set enforcement, strict missing-value rejection, immutable `transform` parameters (impossible to fit on held-out inputs), and contamination detection.

---

## Data Contract & Synthetic Stratified Fixture

Stored in [`fixture.json`](fixture.json) (`synthetic_stratified_preprocessing_fixture`):

- **Schema:** `record_id`, `group_id`, `x1`, `x2`, `label`
- **Feature order:** `("x1", "x2")` (swapped or mismatched feature order raises `ValueError`)
- **Allowed labels:** `{0, 1}` (non-integer, `bool`, or out-of-set labels are rejected)
- **Missing-value policy:** `"reject"` (`None`, `NaN`, `Inf`, `bool`, or text values fail immediately)
- **Eight synthetic rows & fixed stratified split:**

| `record_id` | `group_id` | `x1` | `x2` | `label` | Split |
|---|---|---:|---:|---:|---|
| `r1` | `g1` | `0` | `1` | `0` | `train` |
| `r2` | `g2` | `1` | `1` | `0` | `validation` |
| `r3` | `g3` | `2` | `1` | `0` | `train` |
| `r4` | `g4` | `3` | `1` | `0` | `test` |
| `r5` | `g5` | `4` | `1` | `1` | `train` |
| `r6` | `g6` | `5` | `1` | `1` | `validation` |
| `r7` | `g7` | `6` | `1` | `1` | `train` |
| `r8` | `g8` | `7` | `1` | `1` | `test` |

---

## Anti-Contamination & Verification Results (Synthetic Fixture Only)

Running [`pipeline.py`](pipeline.py) with `seed=42`:

- **Fitted on `train` (`r1, r3, r5, r7`) only:**
  - `mean_ = [3.0, 1.0]` (`dtype=float64`)
  - `scale_ = [sqrt(5) ≈ 2.23606797749979, 1.0]` (zero-variance guard maps `std=0.0` on `x2` to `scale=1.0`)
  - Internal `_mean` and `_scale` arrays are marked read-only (`write=False`), `fit()` rejects `split_name != "train"` and re-fitting, and `transform()` never modifies statistics.
- **Transformed array contracts:**
  - `train`: `shape=(4, 2)`, `dtype=float64`
  - `validation`: `shape=(2, 2)`, `dtype=float64`, values `[[-0.894427191, 0.0], [0.894427191, 0.0]]`
  - `test`: `shape=(2, 2)`, `dtype=float64`, values `[[0.0, 0.0], [1.788854382, 0.0]]`
- **Downstream `KNNClassifier(k=3)` verification:** `validation` accuracy `1.0` (`2/2`), `test` accuracy `1.0` (`2/2`).

---

## Limits & Optional Real-Data Extension Governance

- **Limits:**
  - Eight synthetic rows with 2 features (`x2` constant at `1`) verify scaling immutability, feature-order checks, and contamination rejection, not multi-species Iris morphology.
- **Optional Real-Data Extension:**
  - Any future extension using the UCI Iris dataset (150 rows, 4 features, 3 classes) must separately record:
    1. **Source:** UCI ML Repository URL / checksum.
    2. **Licence:** CC BY 4.0 attribution terms.
    3. **Access requirements:** Download method and local storage exclusions.
    4. **Split design:** Exact stratified 3-class train/validation/test split manifest fit before scaling.

---

## Environment & Automated Check

- **Runtime:** Python `3.9.6`, `numpy == 2.0.2` (offline, CPU-only, bounded).
- **Run unit tests:**

```bash
python3 -m unittest discover -s course-labs/r41-t045 -p "test_*.py"
```

- **Run preprocessing verification CLI:**

```bash
python3 course-labs/r41-t045/pipeline.py
```
