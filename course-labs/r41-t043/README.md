# R41-T043: Language Detection — Character n-Grams Baseline Comparison

**Task:** `R41-T043` · **Task type:** Baseline comparison · **Scope:** Bounded teaching component (`course-labs/r41-t043`)

> **Verification Notice:** All data in `fixture.json` is a **fictional six-record text pipeline fixture** used strictly for **offline CPU-only pipeline verification**. Results here are **not** evidence of real-world language detection accuracy.

---

## Goal

Implement the simplest honest baseline (`MajorityClassBaseline`) for the text classification contract (`record_id`, `text`, `label`), fit parameters strictly on training data, and compare it against a minimal character n-gram (`n=2..3`) Naive Bayes model on explicit held-out validation and test splits.

---

## Data Contract & Fictional Text Fixture

Stored in [`fixture.json`](fixture.json) (`synthetic_text_pipeline_fixture`):

| `record_id` | `text` | `label` | Split |
|---|---|---|---|
| `t1` | `"red apple"` | `1` | `train` |
| `t2` | `"green apple"` | `1` | `train` |
| `t3` | `"blue sky"` | `0` | `train` |
| `t4` | `"dark sky"` | `0` | `validation` |
| `t5` | `"red fruit"` | `1` | `train` |
| `t6` | `"blue cloud"` | `0` | `test` |

- `record_id`: non-empty unique string.
- `text`: non-empty string.
- `label`: integer class label (`not bool`).

---

## Verification Results (Synthetic Fixture Only)

Running [`pipeline.py`](pipeline.py) with `seed=42` (fit strictly on `train = ["t1", "t2", "t3", "t5"]`, where `class_counts = {0: 1, 1: 3}`):

| Model | Train Accuracy | Validation (`t4`) Accuracy | Test (`t6`) Accuracy |
|---|---:|---:|---:|
| `MajorityClassBaseline` (predicts `1`) | `0.75` (`3/4`) | `0.0` (`0/1`) | `0.0` (`0/1`) |
| `CharNgramNaiveBayes` (`n=2..3`, vocab `47`) | `1.0` (`4/4`) | `1.0` (`1/1`) | `1.0` (`1/1`) |

Tie-breaking rule for `MajorityClassBaseline`: highest training count wins; exact ties resolve deterministically to the smallest integer label.

---

## Limits & Optional Real-Data Extension Governance

- **Limits:**
  - The 6-row fixture uses synthetic English phrases (`"red apple"`, `"blue sky"`, etc.) solely to verify training-only baseline fitting and held-out evaluation.
  - It makes zero claims about multilingual character n-gram language detection performance.
- **Optional Real-Data Extension:**
  - Any future extension using a real multilingual corpus must separately record:
    1. **Source:** Dataset URL / release identifier.
    2. **Licence:** Upstream dataset licence and attribution terms.
    3. **Access requirements:** Download method and local storage exclusions.
    4. **Split design:** Language-stratified and source/author-isolated train/validation/test splits.

---

## Environment & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; zero third-party packages required; offline, CPU-only, bounded).
- **Run unit tests:**

```bash
python3 -m unittest discover -s course-labs/r41-t043 -p "test_*.py"
```

- **Run baseline comparison CLI:**

```bash
python3 course-labs/r41-t043/pipeline.py
```
