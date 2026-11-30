# R41-T042: IMDB Reviews — Leakage-Free Split Manifest

**Task:** `R41-T042` · **Task type:** Leakage-free splitting · **Scope:** Bounded teaching component (`course-labs/r41-t042`)

> **Verification Notice:** All data in `fixture.json` is a **fictional six-record text pipeline fixture** used strictly for **offline CPU-only split and pipeline verification**. Results here are **not** evidence of real-world IMDb review sentiment performance.

---

## Goal

Build and verify a deterministic, leakage-free `train` / `validation` / `test` split manifest for the six-record text fixture (`record_id`, `text`, `label`), preserving group/user/time isolation wherever those metadata fields are present and rejecting overlapping record IDs, overlapping groups/users, or chronological leakage.

---

## Data Contract & Fictional Text Fixture

Stored in [`fixture.json`](fixture.json) and explicitly labeled `synthetic_text_pipeline_fixture`:

| `record_id` | `text` | `label` |
|---|---|---|
| `t1` | `"red apple"` | `1` |
| `t2` | `"green apple"` | `1` |
| `t3` | `"blue sky"` | `0` |
| `t4` | `"dark sky"` | `0` |
| `t5` | `"red fruit"` | `1` |
| `t6` | `"blue cloud"` | `0` |

Optional isolation metadata supported by [`pipeline.py`](pipeline.py) when present:
- `group_id` / `user_id` (`str`): All records sharing a group/user stay in a single split.
- `timestamp` (finite numeric epoch or ISO-8601 `str`): Splits are strictly chronological (`max(train) <= min(validation)` and `max(validation) <= min(test)`).

---

## Deterministic Manifest & Verification Results (Synthetic Fixture Only)

Running [`pipeline.py`](pipeline.py) with `seed=42`:

- **Isolation mode (on plain 3-field fixture):** `stratified_record_id`
- **Deterministic split IDs (`seed=42`):**
  - `train`: `["t5", "t4", "t2", "t3"]`
  - `validation`: `["t1"]`
  - `test`: `["t6"]`
  *(Exact manifest verified identical across repeated runs and reversed input ordering via SHA-256 `manifest_digest`: `39d7fead83d6b5e823fcfa2ac4f0c72615fe16c639303a0713b47d930d290318`.)*
- **Logistic regression smoke verification (vocabulary & weights fit strictly on `train`):**
  - `validation` accuracy: `1.0` (`1 / 1`)
  - `test` accuracy: `1.0` (`1 / 1`)

---

## Limits & Optional Real-Data Extension Governance

- **Limits:**
  - The 6-row fixture uses simple non-overlapping color/object words and is designed only to verify split disjointness, isolation checks, and zero-leakage training.
  - It does not reflect real movie review syntax, sarcasm, negation, or domain shift.
- **Optional Real-Data Extension:**
  - Any future extension using a real corpus (such as the IMDb 50K reviews dataset) must separately document:
    1. **Source:** Exact URL / dataset identifier.
    2. **Licence:** Upstream dataset licence and terms of use.
    3. **Access requirements:** Download/authentication procedure and `.gitignore` exclusions.
    4. **Split design:** Exact deduplication, reviewer/movie/time isolation strategy, and fixed manifest commit policy.

---

## Environment & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; zero third-party packages required; offline, CPU-only, bounded).
- **Run unit tests:**

```bash
python3 -m unittest discover -s course-labs/r41-t042 -p "test_*.py"
```

- **Run manifest & verification CLI:**

```bash
python3 course-labs/r41-t042/pipeline.py
```
