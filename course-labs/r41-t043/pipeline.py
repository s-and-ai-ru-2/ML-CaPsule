"""Minimal honest baseline comparison for Language detection - char n-grams (R41-T043).

This module implements the bounded baseline-comparison component for task R41-T043:
- Validates the text contract (`record_id`, `text`, `label`) and explicit disjoint splits.
- Implements `MajorityClassBaseline`: the simplest honest baseline for classification/text,
  fit strictly on training labels (`r1..` / `train` split only) with deterministic tie-breaking.
- Implements `CharNgramNaiveBayes`: a minimal character n-gram (n=2..3) multinomial Naive Bayes
  reference model fit strictly on training text and labels for comparison against the baseline.
- Computes held-out validation and test accuracy without leaking held-out labels into fitting.

Note: The included six-record fixture is a fictional text pipeline fixture for
pipeline verification only, not a real language-detection dataset.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

REQUIRED_FIELDS: tuple[str, ...] = ("record_id", "text", "label")
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
DEFAULT_FIXTURE_PATH: Path = Path(__file__).resolve().parent / "fixture.json"


def validate_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Validate text records (`record_id`, `text`, `label`) and reject malformed inputs."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be a sequence of mappings")

    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"row {idx}: record must be a mapping")
        for field in REQUIRED_FIELDS:
            if field not in rec:
                raise ValueError(f"row {idx}: missing required field '{field}'")

        rec_id = rec["record_id"]
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError(f"row {idx}: record_id must be a non-empty string")
        if rec_id in seen_ids:
            raise ValueError(f"row {idx}: duplicate record_id '{rec_id}'")
        seen_ids.add(rec_id)

        text = rec["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"row {idx} ({rec_id}): text must be a non-empty string")

        label = rec["label"]
        if isinstance(label, bool) or not isinstance(label, int):
            raise ValueError(f"row {idx} ({rec_id}): label must be an int, got {label!r}")

        validated.append({"record_id": rec_id, "text": text, "label": label})
    return validated


def validate_splits(
    records: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Sequence[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Enforce disjoint, complete train/validation/test splits."""
    by_id = {rec["record_id"]: dict(rec) for rec in records}
    assigned: dict[str, str] = {}
    partitioned: dict[str, list[dict[str, Any]]] = {}

    for split_name in SPLIT_NAMES:
        if split_name not in splits:
            raise ValueError(f"Missing required split '{split_name}'")
        ids = list(splits[split_name])
        if not ids:
            raise ValueError(f"Split '{split_name}' must not be empty")

        rows: list[dict[str, Any]] = []
        for rec_id in ids:
            if rec_id not in by_id:
                raise ValueError(f"Split '{split_name}' references unknown record_id '{rec_id}'")
            if rec_id in assigned:
                raise ValueError(
                    f"Split leakage: '{rec_id}' appears in '{assigned[rec_id]}' and '{split_name}'"
                )
            assigned[rec_id] = split_name
            rows.append(by_id[rec_id])
        partitioned[split_name] = rows

    unassigned = sorted(set(by_id.keys()) - set(assigned.keys()))
    if unassigned:
        raise ValueError(f"Unassigned record_id(s): {unassigned}")
    return partitioned


class MajorityClassBaseline:
    """Simplest honest text classification baseline predicting the training majority label."""

    def __init__(self) -> None:
        self.majority_label: int | None = None
        self.class_counts: dict[int, int] = {}

    def fit(self, train_records: Sequence[Mapping[str, Any]]) -> "MajorityClassBaseline":
        """Learn majority class strictly from training rows (smallest label breaks ties)."""
        if not train_records:
            raise ValueError("Cannot fit MajorityClassBaseline on empty training data")
        counts = Counter(int(row["label"]) for row in train_records)
        # Highest count wins; deterministic tie-break by smallest integer label.
        winner = min(counts.keys(), key=lambda lbl: (-counts[lbl], lbl))
        self.class_counts = dict(sorted(counts.items()))
        self.majority_label = winner
        return self

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[int]:
        """Predict the learned training majority label for every input record."""
        if self.majority_label is None:
            raise RuntimeError("MajorityClassBaseline must be fit before calling predict")
        return [self.majority_label for _ in records]


def extract_char_ngrams(text: str, *, min_n: int = 2, max_n: int = 3) -> list[str]:
    """Extract lowercase character n-grams over non-empty normalized text."""
    cleaned = " ".join(text.lower().split())
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        if len(cleaned) < n:
            continue
        for idx in range(len(cleaned) - n + 1):
            grams.append(cleaned[idx : idx + n])
    return grams


class CharNgramNaiveBayes:
    """Minimal CPU-only character n-gram Multinomial Naive Bayes classifier."""

    def __init__(self, *, min_n: int = 2, max_n: int = 3, alpha: float = 1.0) -> None:
        self.min_n = min_n
        self.max_n = max_n
        self.alpha = alpha
        self.classes: tuple[int, ...] = ()
        self.vocab: tuple[str, ...] = ()
        self.log_priors: dict[int, float] = {}
        self.log_likelihoods: dict[int, dict[str, float]] = {}
        self.unk_log_prob: dict[int, float] = {}

    def fit(self, train_records: Sequence[Mapping[str, Any]]) -> "CharNgramNaiveBayes":
        """Fit character n-gram statistics strictly on training rows."""
        if not train_records:
            raise ValueError("Cannot fit CharNgramNaiveBayes on empty training data")

        class_doc_counts: Counter[int] = Counter()
        ngram_counts: dict[int, Counter[str]] = {}
        vocab_set: set[str] = set()

        for row in train_records:
            lbl = int(row["label"])
            class_doc_counts[lbl] += 1
            grams = extract_char_ngrams(row["text"], min_n=self.min_n, max_n=self.max_n)
            ngram_counts.setdefault(lbl, Counter()).update(grams)
            vocab_set.update(grams)

        self.classes = tuple(sorted(class_doc_counts.keys()))
        self.vocab = tuple(sorted(vocab_set))
        vocab_size = max(1, len(self.vocab))
        total_docs = float(len(train_records))

        self.log_priors = {
            cls: math.log(class_doc_counts[cls] / total_docs) for cls in self.classes
        }
        self.log_likelihoods = {}
        self.unk_log_prob = {}

        for cls in self.classes:
            cls_counter = ngram_counts[cls]
            total_grams = sum(cls_counter.values())
            denom = total_grams + self.alpha * vocab_size
            self.log_likelihoods[cls] = {
                gram: math.log((cls_counter[gram] + self.alpha) / denom)
                for gram in self.vocab
            }
            self.unk_log_prob[cls] = math.log(self.alpha / denom)
        return self

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[int]:
        """Predict labels for input records using only fitted training parameters."""
        if not self.classes:
            raise RuntimeError("CharNgramNaiveBayes must be fit before calling predict")

        preds: list[int] = []
        for row in records:
            grams = extract_char_ngrams(row["text"], min_n=self.min_n, max_n=self.max_n)
            best_cls = self.classes[0]
            best_score = -math.inf
            for cls in self.classes:
                score = self.log_priors[cls]
                cls_ll = self.log_likelihoods[cls]
                unk = self.unk_log_prob[cls]
                for gram in grams:
                    score += cls_ll.get(gram, unk)
                if score > best_score:
                    best_score = score
                    best_cls = cls
            preds.append(best_cls)
        return preds


def compute_accuracy(
    records: Sequence[Mapping[str, Any]],
    predictions: Sequence[int],
) -> dict[str, Any]:
    """Compute exact accuracy and per-record predictions on a split."""
    if len(records) != len(predictions):
        raise ValueError("records and predictions must have equal length")
    if not records:
        raise ValueError("Cannot evaluate on empty records")

    correct = sum(1 for row, pred in zip(records, predictions) if int(row["label"]) == int(pred))
    return {
        "count": len(records),
        "correct": correct,
        "accuracy": correct / len(records),
        "predictions": [
            {
                "record_id": row["record_id"],
                "label": int(row["label"]),
                "pred": int(pred),
            }
            for row, pred in zip(records, predictions)
        ],
    }


def load_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load the synthetic text baseline fixture JSON from disk."""
    with Path(fixture_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "records" not in payload or "splits" not in payload:
        raise ValueError("Fixture JSON must contain 'records' and 'splits'")
    return payload


def run_pipeline(
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit majority baseline and char n-gram NB strictly on train, evaluate on held-out splits."""
    rng = random.Random(seed)
    _ = rng.random()

    payload = load_fixture(fixture_path)
    validated = validate_records(payload["records"])
    splits = validate_splits(validated, payload["splits"])

    majority_model = MajorityClassBaseline().fit(splits["train"])
    ngram_model = CharNgramNaiveBayes(min_n=2, max_n=3, alpha=1.0).fit(splits["train"])

    majority_metrics = {
        split_name: compute_accuracy(splits[split_name], majority_model.predict(splits[split_name]))
        for split_name in SPLIT_NAMES
    }
    ngram_metrics = {
        split_name: compute_accuracy(splits[split_name], ngram_model.predict(splits[split_name]))
        for split_name in SPLIT_NAMES
    }

    return {
        "task_id": "R41-T043",
        "fixture_name": payload.get("fixture_name"),
        "fixture_label": payload.get("fixture_label"),
        "is_synthetic": bool(payload.get("is_synthetic", False)),
        "evaluation_scope": "pipeline_verification_only_not_real_world_performance",
        "seed": seed,
        "split_ids": {k: [r["record_id"] for r in v] for k, v in splits.items()},
        "majority_baseline": {
            "majority_label": majority_model.majority_label,
            "train_class_counts": majority_model.class_counts,
            "metrics": majority_metrics,
        },
        "char_ngram_nb": {
            "vocab_size": len(ngram_model.vocab),
            "metrics": ngram_metrics,
        },
    }


def main() -> int:
    """CLI entrypoint printing baseline comparison verification output."""
    print(json.dumps(run_pipeline(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
