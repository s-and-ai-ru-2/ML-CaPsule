# R41-T044: Fashion-MNIST — Random-Forest Metric Correctness

**Task:** `R41-T044` · **Task type:** Metric correctness · **Scope:** Bounded teaching component (`course-labs/r41-t044`)

> **Verification Notice:** All data in `fixture.json` is a **CPU smoke fixture** of six synthetic `4x4` grayscale images used strictly for **offline metric and pipeline verification**. Results here are **not** evidence of real-world Fashion-MNIST classification performance.

---

## Goal

Implement and independently cross-check classification and regression evaluation metrics with explicit averaging modes (`binary`, `macro`, `micro`) and explicit zero-denominator handling (`0.0`, `1.0`, or `"raise"`), verified against canonical sanity examples and a synthetic `4x4` grayscale image smoke fixture.

---

## Data Contract & CPU Smoke Fixture

Stored in [`fixture.json`](fixture.json) (`synthetic_4x4_grayscale_smoke_fixture`):

- **Schema:** `record_id` (unique non-empty `str`), `group_id` (non-empty `str`), `pixels` (`4x4` integer matrix in `[0, 255]`), `label` (`0` or `1`).
- **Six synthetic images:**
  - `img1` (`g1`), `img2` (`g2`), `img3` (`g3`): `4x4` all-zero grayscale images (`label = 0`)
  - `img4` (`g4`), `img5` (`g5`), `img6` (`g6`): `4x4` images with white main diagonal `255` (`label = 1`)
- **Explicit group-disjoint splits:** `train=["img1", "img4"]`, `validation=["img2", "img5"]`, `test=["img3", "img6"]`.

---

## Averaging & Zero-Denominator Rules

Implemented in [`pipeline.py`](pipeline.py) (`compute_classification_metrics` and cross-checked with `independent_binary_metric_crosscheck`):

- **Averaging (`average`):**
  - `"binary"`: evaluates `pos_label=1` precision, recall, and F1.
  - `"macro"`: unweighted arithmetic mean across all sorted unique labels appearing in `truth` or `prediction`.
  - `"micro"`: pools `TP`, `FP`, and `FN` across all sorted unique labels prior to division.
- **Zero-denominator policy (`zero_division`):**
  - `0.0` (default): returns `0.0` when `TP + FP == 0`, `TP + FN == 0`, or `precision + recall == 0`.
  - `1.0`: returns `1.0` on zero denominator.
  - `"raise"`: raises `ZeroDivisionError`.

---

## Canonical & Smoke Verification Results

- **Canonical classification check (`truth=[1,1,0,0]`, `prediction=[1,0,1,0]`):**
  `precision = 0.5`, `recall = 0.5`, `f1 = 0.5`, `accuracy = 0.5` (identical across `binary`, `macro`, `micro`, and `independent_binary_metric_crosscheck`).
- **Canonical regression check (`truth=[1,2,3]`, `prediction=[1,3,2]`):**
  `MAE = 2/3` (`0.6666666666666666`).
- **CPU smoke fixture (`DecisionStumpForest`, `n_estimators=5`, `seed=42`, fit on `train` only):**
  `train`, `validation`, and `test` each achieve `accuracy = 1.0`, `precision = 1.0`, `recall = 1.0`, `f1 = 1.0`, matching the independent confusion-matrix cross-check.

---

## Limits & Optional Real-Data Extension Governance

- **Limits:**
  - Six linearly separable `4x4` diagonal vs. all-zero images serve only to verify metric math, zero-denominator policies, and group-disjoint evaluation.
  - This is not a benchmark on the 70,000-image `28x28` 10-class Fashion-MNIST dataset.
- **Optional Real-Data Extension:**
  - Any future extension using real Fashion-MNIST must separately document:
    1. **Source:** Official Zalando Fashion-MNIST repository / checksums.
    2. **Licence:** MIT Licence terms.
    3. **Access requirements:** Download script and `.gitignore` exclusions for binary image archives.
    4. **Split design:** Official 60k/10k train/test partition plus dedicated validation split.

---

## Environment & Automated Check

- **Runtime:** Python `3.9.6` (standard library only; zero third-party packages required; offline, CPU-only, bounded).
- **Run unit tests:**

```bash
python3 -m unittest discover -s course-labs/r41-t044 -p "test_*.py"
```

- **Run metric verification CLI:**

```bash
python3 course-labs/r41-t044/pipeline.py
```
