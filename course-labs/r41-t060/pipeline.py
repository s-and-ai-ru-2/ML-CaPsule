"""Safe JSON-serialized text topic-clustering pipeline with schema validation for R41-T060."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_TRAIN_SCHEMA = ("record_id", "text", "label")
REQUIRED_INFER_SCHEMA = ("record_id", "text")
SCHEMA_VERSION = "1.0.0"
MODEL_TYPE = "bow_topic_naive_bayes"
PREDICTION_TOLERANCE = 1e-12
ALLOWED_MODEL_KEYS = {
    "schema_version",
    "model_type",
    "seed",
    "alpha",
    "vocabulary",
    "classes",
    "class_log_priors",
    "token_log_probs",
    "unk_log_probs",
    "is_synthetic_fixture_model",
}


def load_fixture(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the 6-record fictional text fixture."""
    fixture_path = path or (Path(__file__).resolve().parent / "fixture.json")
    with fixture_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not payload.get("is_synthetic", False):
        raise ValueError("Fixture must be explicitly marked is_synthetic=true.")
    validate_labelled_records(payload.get("records", []))
    return payload


def validate_labelled_records(records: list[dict[str, Any]]) -> None:
    """Validate training/evaluation records with schema (record_id, text, label)."""
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list.")
    seen: set[str] = set()
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} must be a dict.")
        missing = [k for k in REQUIRED_TRAIN_SCHEMA if k not in row]
        if missing:
            raise ValueError(f"Row {idx} missing fields: {missing}")
        rid = row["record_id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"Invalid or duplicate record_id at row {idx}.")
        seen.add(rid)
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Row {rid} text must be a non-empty string.")
        if isinstance(row["label"], bool) or row["label"] not in (0, 1):
            raise ValueError(f"Row {rid} label must be 0 or 1.")


def validate_inference_records(records: list[dict[str, Any]]) -> None:
    """Validate inference-time inputs requiring only (record_id, text) without labels or training data."""
    if not isinstance(records, list) or not records:
        raise ValueError("Inference records must be a non-empty list.")
    seen: set[str] = set()
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ValueError(f"Inference row {idx} must be a dict.")
        missing = [k for k in REQUIRED_INFER_SCHEMA if k not in row]
        if missing:
            raise ValueError(f"Inference row {idx} missing required fields: {missing}")
        allowed = set(REQUIRED_INFER_SCHEMA) | {"label"}
        extra = set(row.keys()) - allowed
        if extra:
            raise ValueError(f"Inference row {idx} has unexpected fields: {sorted(extra)}")
        rid = row["record_id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError(f"Invalid or duplicate inference record_id at row {idx}.")
        seen.add(rid)
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Inference row {rid} text must be a non-empty string.")


def partition_splits(
    records: list[dict[str, Any]],
    split_spec: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Partition records into explicit disjoint train/validation/test splits."""
    validate_labelled_records(records)
    by_id = {r["record_id"]: r for r in records}
    required = ("train", "validation", "test")
    if set(split_spec.keys()) != set(required):
        raise ValueError(f"explicit_splits must contain {required}.")
    seen: set[str] = set()
    splits: dict[str, list[dict[str, Any]]] = {}
    for name in required:
        ids = split_spec[name]
        if not ids:
            raise ValueError(f"Split '{name}' must not be empty.")
        rows = []
        for rid in ids:
            if rid not in by_id or rid in seen:
                raise ValueError(f"Invalid or leaked record_id '{rid}' in split '{name}'.")
            seen.add(rid)
            rows.append(by_id[rid])
        splits[name] = rows
    if len(seen) != len(records):
        raise ValueError("All records must be assigned to train/validation/test.")
    return splits


def _tokenize(text: str) -> list[str]:
    return [tok for tok in text.lower().split() if tok]


def fit_text_topic_model(
    train_records: list[dict[str, Any]],
    seed: int = 42,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit a deterministic Laplace-smoothed BoW topic classifier strictly on training records."""
    validate_labelled_records(train_records)
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("alpha must be positive and finite.")

    vocab_set: set[str] = set()
    class_doc_counts: Counter[int] = Counter()
    class_token_counts: dict[int, Counter[str]] = {0: Counter(), 1: Counter()}
    class_total_tokens: Counter[int] = Counter()

    for row in train_records:
        label = int(row["label"])
        tokens = _tokenize(row["text"])
        class_doc_counts[label] += 1
        for tok in tokens:
            vocab_set.add(tok)
            class_token_counts[label][tok] += 1
            class_total_tokens[label] += 1

    vocabulary = sorted(vocab_set)
    vocab_size = len(vocabulary)
    total_docs = len(train_records)

    class_log_priors: dict[str, float] = {}
    token_log_probs: dict[str, dict[str, float]] = {}
    unk_log_probs: dict[str, float] = {}

    for cls in (0, 1):
        cls_key = str(cls)
        if class_doc_counts[cls] == 0:
            raise ValueError(f"Training split missing examples for class {cls}.")
        class_log_priors[cls_key] = math.log(class_doc_counts[cls] / total_docs)
        denom = class_total_tokens[cls] + alpha * vocab_size
        token_log_probs[cls_key] = {
            tok: math.log((class_token_counts[cls][tok] + alpha) / denom)
            for tok in vocabulary
        }
        unk_log_probs[cls_key] = math.log(alpha / denom)

    model = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "seed": seed,
        "alpha": alpha,
        "vocabulary": vocabulary,
        "classes": [0, 1],
        "class_log_priors": class_log_priors,
        "token_log_probs": token_log_probs,
        "unk_log_probs": unk_log_probs,
        "is_synthetic_fixture_model": True,
    }
    validate_model_bundle(model)
    return model


def validate_model_bundle(model: dict[str, Any]) -> dict[str, Any]:
    """Validate serialized JSON model schema, version, and parameter shapes."""
    if not isinstance(model, dict):
        raise ValueError("Model bundle must be a JSON object.")
    missing = ALLOWED_MODEL_KEYS - set(model.keys())
    extra = set(model.keys()) - ALLOWED_MODEL_KEYS
    if missing or extra:
        raise ValueError(f"Model schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    if model["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"Model schema_version mismatch: got {model['schema_version']!r}, expected {SCHEMA_VERSION!r}."
        )
    if model["model_type"] != MODEL_TYPE:
        raise ValueError(f"Unsupported model_type: {model['model_type']!r}")
    if model["classes"] != [0, 1]:
        raise ValueError("classes must be [0, 1].")
    vocab = model["vocabulary"]
    if not isinstance(vocab, list) or not vocab:
        raise ValueError("vocabulary must be a non-empty list.")
    for cls_key in ("0", "1"):
        if cls_key not in model["class_log_priors"] or not math.isfinite(model["class_log_priors"][cls_key]):
            raise ValueError(f"Missing or non-finite prior for class {cls_key}.")
        if cls_key not in model["unk_log_probs"] or not math.isfinite(model["unk_log_probs"][cls_key]):
            raise ValueError(f"Missing or non-finite unk_log_prob for class {cls_key}.")
        probs_map = model["token_log_probs"].get(cls_key, {})
        if set(probs_map.keys()) != set(vocab):
            raise ValueError(f"token_log_probs['{cls_key}'] keys do not match vocabulary.")
        if any(not math.isfinite(v) for v in probs_map.values()):
            raise ValueError(f"Non-finite token_log_prob in class {cls_key}.")
    return model


def save_model_json(model: dict[str, Any], path: Path) -> None:
    """Save validated model parameters safely as JSON (never pickle)."""
    if path.suffix.lower() in {".pkl", ".pickle"}:
        raise ValueError("Pickle serialization is forbidden; use .json.")
    validate_model_bundle(model)
    path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


def load_model_json(path: Path) -> dict[str, Any]:
    """Load and validate model parameters safely from JSON (rejecting pickle files)."""
    if path.suffix.lower() in {".pkl", ".pickle"}:
        raise ValueError("Untrusted pickle loading is forbidden; only JSON is allowed.")
    with path.open("r", encoding="utf-8") as fh:
        model = json.load(fh)
    return validate_model_bundle(model)


def predict(records: list[dict[str, Any]], model: dict[str, Any]) -> dict[str, Any]:
    """Expose inference-time prediction with strict schema validation and no training data needed."""
    validate_model_bundle(model)
    validate_inference_records(records)

    predicted_labels: list[int] = []
    prob_class_1: list[float] = []
    per_record: list[dict[str, Any]] = []

    for row in records:
        tokens = _tokenize(row["text"])
        scores: dict[int, float] = {}
        for cls in (0, 1):
            cls_key = str(cls)
            score = float(model["class_log_priors"][cls_key])
            tok_map = model["token_log_probs"][cls_key]
            unk = float(model["unk_log_probs"][cls_key])
            for tok in tokens:
                score += float(tok_map.get(tok, unk))
            scores[cls] = score

        max_s = max(scores[0], scores[1])
        exp0 = math.exp(scores[0] - max_s)
        exp1 = math.exp(scores[1] - max_s)
        p1 = exp1 / (exp0 + exp1)
        if not math.isfinite(p1):
            raise ValueError("Non-finite probability computed.")
        pred_label = 1 if scores[1] >= scores[0] else 0

        predicted_labels.append(pred_label)
        prob_class_1.append(p1)
        per_record.append(
            {
                "record_id": row["record_id"],
                "predicted_label": pred_label,
                "prob_class_1": p1,
            }
        )

    return {
        "schema_version": model["schema_version"],
        "predicted_labels": predicted_labels,
        "prob_class_1": prob_class_1,
        "prediction_shape": [len(predicted_labels)],
        "records": per_record,
    }


def run_topic_pipeline(
    model_output_path: Path | None = None,
    fixture_path: Path | None = None,
) -> dict[str, Any]:
    """Train on t1..t4, save JSON parameters, reload, and verify exact prediction agreement."""
    fixture = load_fixture(fixture_path)
    splits = partition_splits(fixture["records"], fixture["explicit_splits"])

    model = fit_text_topic_model(splits["train"], seed=42, alpha=1.0)
    # Inference inputs strip labels to prove no training data or labels are needed at inference
    val_infer = [{"record_id": r["record_id"], "text": r["text"]} for r in splits["validation"]]
    test_infer = [{"record_id": r["record_id"], "text": r["text"]} for r in splits["test"]]

    val_before = predict(val_infer, model)
    test_before = predict(test_infer, model)

    if model_output_path is not None:
        save_model_json(model, model_output_path)
        reloaded = load_model_json(model_output_path)
    else:
        reloaded = validate_model_bundle(json.loads(json.dumps(model)))

    val_after = predict(val_infer, reloaded)
    test_after = predict(test_infer, reloaded)

    max_diff = max(
        [abs(a - b) for a, b in zip(val_before["prob_class_1"], val_after["prob_class_1"])]
        + [abs(a - b) for a, b in zip(test_before["prob_class_1"], test_after["prob_class_1"])]
    )

    return {
        "task_id": "R41-T060",
        "is_synthetic": True,
        "pipeline_verification_only": True,
        "schema_version": SCHEMA_VERSION,
        "tolerance": PREDICTION_TOLERANCE,
        "max_reload_prob_diff": max_diff,
        "splits": {name: [r["record_id"] for r in rows] for name, rows in splits.items()},
        "validation": {
            "expected_labels": [r["label"] for r in splits["validation"]],
            "before_reload": val_before,
            "after_reload": val_after,
        },
        "test": {
            "expected_labels": [r["label"] for r in splits["test"]],
            "before_reload": test_before,
            "after_reload": test_after,
        },
    }
