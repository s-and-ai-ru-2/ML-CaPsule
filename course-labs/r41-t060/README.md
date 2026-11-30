# R41-T060: 20 Newsgroups – Topic Clustering (JSON Model Serialization & Schema Validation)

> **Synthetic Verification Notice:** All results here use a 6-record fictional text pipeline fixture (`fixture.json`) and **must not** be interpreted as evidence of real-world, clinical, or 20 Newsgroups corpus performance.

## Purpose

Saves and reloads a small deterministic bag-of-words topic classifier using **safe JSON** serialization (explicitly rejecting `.pkl`/`.pickle` files) and exposes `predict(records, model)` with strict schema/version validation requiring no training data or credentials at inference time.

## Data Contract & Explicit Splits

- **Schema:** `(record_id, text, label)` for training/evaluation; `(record_id, text)` only for inference.
- **Fixture:** Six fictional records `t1..t6` with texts `["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"]` and labels `[1, 1, 0, 0, 1, 0]`.
- **Explicit disjoint splits:** `train: [t1, t2, t3, t4]`, `validation: [t5]`, `test: [t6]`.

## Serialization & Schema Guarantees

- Parameters are saved/loaded via JSON (`schema_version = "1.0.0"`, `model_type = "bow_topic_naive_bayes"`).
- Before/after reload predictions and probabilities match within `1e-12` tolerance (`0.0` observed difference).
- Schema/version mismatches, missing/extra fields, empty text, and `.pkl`/`.pickle` paths fail with `ValueError`.

## Limits & Optional Real-Data Extension

- Evaluates interface serialization and schema validation on a 6-phrase synthetic fixture only.
- **Optional real-data extension:** If extending to the 20 Newsgroups corpus (`https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset` / UCI source, public non-commercial academic corpus, no credentials required), separately document header/quote stripping (`remove=('headers', 'footers', 'quotes')`), vocabulary limits, and chronological/by-date train-test splits.

## Verification

```bash
python3 -m unittest discover -s course-labs/r41-t060 -p "test_*.py"
python3 course-labs/r41-t060/run_check.py
```

Evidence outputs are saved in `work/R41-T060/`.
