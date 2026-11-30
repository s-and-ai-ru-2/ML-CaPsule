# R41-T056: Car Evaluation – Decision Tree (Bounded Smoke Pipeline)

> **Synthetic Verification Notice:** All results here use a synthetic 8-row pipeline verification fixture (`fixture.json`) and **must not** be interpreted as evidence of real-world, clinical, or UCI Car Evaluation dataset performance.

## Purpose

Implements an offline, CPU-only, bounded classification pipeline smoke test using pure Python standard library (`DecisionStumpClassifier` plus an explicitly labelled `NaiveConstantBaseline`).

## Data Contract & Fixed Stratified Split

- **Schema:** `(record_id, group_id, x1, x2, label)`
- **Fixture:** 8 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5, 6, 7]`, `x2 = 1`, `label = [0, 0, 0, 0, 1, 1, 1, 1]`.
- **Fixed stratified split (zero record/group overlap):**
  - `train`: `car_01`, `car_03`, `car_06`, `car_08` (groups `grp_train_0`, `grp_train_1`; 2 class-0, 2 class-1)
  - `validation`: `car_02`, `car_07` (groups `grp_val_0`, `grp_val_1`; 1 class-0, 1 class-1)
  - `test`: `car_04`, `car_05` (groups `grp_test_0`, `grp_test_1`; 1 class-0, 1 class-1)

## Bounds & Results

- Sample limit: `<= 32` (8 used)
- Training budget: `<= 1` epoch, `<= 20` update steps (3 threshold evaluation steps used)
- Output guarantees: finite Gini impurity and binary log-loss, expected prediction shape `[2]` for validation and test splits, deterministic with `seed=42`.
- Constant/naive baseline: `NaiveConstantBaseline` is explicitly tagged `is_naive_constant_baseline = True`.

## Limits & Optional Real-Data Extension

- This bounded smoke test asserts interface correctness, split isolation, and finite deterministic outputs rather than real-world predictive accuracy.
- **Optional real-data extension:** If extending to the UCI Car Evaluation dataset (`https://archive.ics.uci.edu/dataset/19/car+evaluation`, CC BY 4.0 licence, public download without credentials), separately document the categorical feature encoding, stratified group/record split design, and licence terms before running any benchmark.

## Verification

```bash
python3 -m unittest discover -s course-labs/r41-t056 -p "test_*.py"
python3 course-labs/r41-t056/run_check.py
```

Evidence outputs are saved in `work/R41-T056/`.
