# R41-T041: Concrete Strength — Regression Data Contract

**Task:** `R41-T041` · **Task type:** Dataset contract · **Scope:** Bounded teaching component (`course-labs/r41-t041`)

> **Verification Notice:** All data in `fixture.json` is a **synthetic deterministic formula fixture** used strictly for **offline CPU-only pipeline verification**. Results here are **not** evidence of real-world Concrete Compressive Strength performance or clinical/engineering validity.

---

## Goal

Implement and verify a strict schema validator and explicit train/validation/test contract for the regression input fields:

- `record_id`
- `x1`
- `x2`
- `target`

The validator checks **every row and every field without silently dropping records**, reporting `(row_index, record_id, field, reason)` for every failure.

---

## Data Contract

| Field | Required Type | Constraints | Failure Reporting |
|---|---|---|---|
| `record_id` | `str` | Present, non-empty/non-whitespace string, globally unique across the batch | Reports `record_id` (or `null` if missing), `field="record_id"`, and specific reason (missing, wrong type, empty, or duplicate with first row index) |
| `x1` | `int \| float` | Finite scalar numeric value (`not bool`, `not str`, not list/dict/tensor, `math.isfinite`) | Reports `record_id`, `field="x1"`, and specific reason |
| `x2` | `int \| float` | Finite scalar numeric value (`not bool`, `not str`, not list/dict/tensor, `math.isfinite`) | Reports `record_id`, `field="x2"`, and specific reason |
| `target` | `int \| float` | Finite scalar numeric value (`not bool`, `not str`, not list/dict/tensor, `math.isfinite`) | Reports `record_id`, `field="target"`, and specific reason |

Strict schema mode (`strict_fields=True`, default) also rejects unexpected extra fields so schema drift or leaked columns cannot pass silently.

---

## Synthetic Deterministic Formula Fixture

Stored in [`fixture.json`](fixture.json) and explicitly labeled `synthetic_deterministic_formula_fixture`:

- **Formula:** `x1 = [0, 1, 2, 3, 4, 5]`, `x2 = 1`, `target = 2 * x1 + 1`
- **Explicit split separation:**
  - `train`: `r1`, `r2`, `r3`, `r4` (`x1 in [0, 1, 2, 3]`, `target in [1, 3, 5, 7]`)
  - `validation`: `r5` (`x1 = 4`, `target = 9`)
  - `test`: `r6` (`x1 = 5`, `target = 11`)

Split validation rejects missing splits, unknown IDs, overlapping split memberships (split leakage), and unassigned records.

---

## Pipeline Verification Results (Synthetic Fixture Only)

Running [`pipeline.py`](pipeline.py) with fixed seed `42` on the synthetic fixture:

- **Validation status:** `6 / 6` records valid, `0` failures.
- **Fit (training rows `r1..r4` only):** `weight_x1 = 2.0`, `weight_x2 = 0.0` (constant `x2 = 1` carries zero variance in the fixture), `bias = 1.0`.
- **Validation (`r5`):** `y_true = 9.0`, `y_pred = 9.0`, `MAE = 0.0`, `RMSE = 0.0`.
- **Test (`r6`):** `y_true = 11.0`, `y_pred = 11.0`, `MAE = 0.0`, `RMSE = 0.0`.

---

## Limits & Optional Real-Data Extension Governance

- **Limits:**
  - This component verifies schema enforcement, error reporting, and split isolation on 6 synthetic rows (`x2` constant at `1`).
  - It does not model real cement, water, aggregate, or curing-age physics and cannot be substituted for real-world Concrete Compressive Strength evaluation.
- **Optional Real-Data Extension:**
  - Any future extension using real data (for example, the UCI Concrete Compressive Strength dataset) must separately record:
    1. **Source:** Exact URL / DOI / version identifier.
    2. **Licence:** Upstream dataset licence and redistribution terms.
    3. **Access requirements:** Download method, credentials (if any), and local storage exclusions.
    4. **Split design:** Explicit batch/mix/group-aware train/validation/test split rationale to prevent leakage.

---

## Environment & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; zero third-party packages required; offline, CPU-only, bounded).
- **Run unit tests:**

```bash
python3 -m unittest discover -s course-labs/r41-t041 -p "test_*.py"
```

- **Run pipeline verification CLI:**

```bash
python3 course-labs/r41-t041/pipeline.py
```
