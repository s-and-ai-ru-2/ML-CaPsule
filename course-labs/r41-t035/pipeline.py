"""Bounded offline CPU-only explicit preprocessing pipeline (pure Python stdlib).

Task: R41-T035 (World happiness report - EDA + regression: Make preprocessing explicit).

Implements:
1. ExplicitNumericPreprocessor: fits missing-value imputation means and standardization
   parameters (mean, std with zero-variance fallback scale=1.0) strictly on training rows.
2. Read-only public transform() interface: never mutates or fits parameters on held-out
   validation/test rows; returns explicit (values, dtype="float64", shape=(N, 2),
   feature_order=("x1", "x2")).
3. Contamination guard: explicitly rejects fitting on any record tagged as validation/test
   or overlapping held-out IDs, raising PreprocessingContaminationError.
4. Deterministic formula fixture evaluation (x1=[0..5], x2=1, target=2*x1+1; r1..r4 train,
   r5 validation, r6 test) plus train-only linear regression verification.

All synthetic datasets here are strictly for pipeline verification only and are NOT a
substitute for the World Happiness Report dataset or real-world/clinical performance evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


DEFAULT_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "deterministic_formula_fixture.json"
)
FEATURE_ORDER: tuple[str, str] = ("x1", "x2")
OUTPUT_DTYPE = "float64"
SYNTHETIC_PIPELINE_DISCLAIMER = (
    "Synthetic deterministic formula fixture results are for pipeline verification only, "
    "not evidence of World Happiness Report real-world or clinical performance."
)


class PreprocessingContractError(ValueError):
    """Raised when input records violate schema or feature-type contracts."""


class PreprocessingContaminationError(PreprocessingContractError):
    """Raised when held-out validation/test records contaminate training preprocessing fit."""


@dataclass(frozen=True)
class PreprocessorRecord:
    record_id: str
    x1: float | None
    x2: float | None
    target: float
    split: str | None = None


@dataclass(frozen=True)
class TransformedBatch:
    """Immutable transformed output with explicit values, dtype, shape, and feature order."""

    record_ids: tuple[str, ...]
    feature_order: tuple[str, str]
    dtype: str
    shape: tuple[int, int]
    values: tuple[tuple[float, float], ...]


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_preprocessing_records(
    records: Sequence[Mapping[str, Any]], *, allow_missing_features: bool = True
) -> list[PreprocessorRecord]:
    """Validate (record_id, x1, x2, target) records without silent drops."""
    if isinstance(records, Mapping) or not isinstance(records, Sequence) or not records:
        raise PreprocessingContractError("records must be a non-empty sequence of mappings")

    validated: list[PreprocessorRecord] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(records):
        if not isinstance(raw, Mapping):
            raise PreprocessingContractError(f"record[{idx}] must be a mapping")
        rid = raw.get("record_id")
        if not isinstance(rid, str) or not rid or rid.strip() != rid:
            raise PreprocessingContractError(
                f"record[{idx}] field 'record_id' must be a non-empty trimmed string"
            )
        if rid in seen_ids:
            raise PreprocessingContractError(f"duplicate record_id {rid!r}")
        seen_ids.add(rid)

        if "target" not in raw or not _is_finite_real(raw["target"]):
            raise PreprocessingContractError(
                f"record {rid!r} field 'target' must be a finite real number"
            )

        parsed_features: dict[str, float | None] = {}
        for feat in FEATURE_ORDER:
            if feat not in raw:
                raise PreprocessingContractError(
                    f"record {rid!r} missing required feature {feat!r}"
                )
            val = raw[feat]
            if val is None:
                if not allow_missing_features:
                    raise PreprocessingContractError(
                        f"record {rid!r} feature {feat!r} cannot be None"
                    )
                parsed_features[feat] = None
            elif _is_finite_real(val):
                parsed_features[feat] = float(val)
            else:
                raise PreprocessingContractError(
                    f"record {rid!r} feature {feat!r} must be finite numeric or None, got {val!r}"
                )

        split_tag = raw.get("split")
        if split_tag is not None and not isinstance(split_tag, str):
            raise PreprocessingContractError(
                f"record {rid!r} field 'split' must be a string when present"
            )

        validated.append(
            PreprocessorRecord(
                record_id=rid,
                x1=parsed_features["x1"],
                x2=parsed_features["x2"],
                target=float(raw["target"]),
                split=split_tag,
            )
        )
    return validated


class ExplicitNumericPreprocessor:
    """Train-only missing-value mean imputer and standard scaler preserving feature order & float64.

    The public `transform()` method is strictly read-only: it never modifies fitted
    imputation or scaling parameters and cannot be used to fit on held-out records.
    """

    def __init__(self, feature_order: tuple[str, str] = FEATURE_ORDER) -> None:
        if tuple(feature_order) != FEATURE_ORDER:
            raise PreprocessingContractError(
                f"feature_order must be {FEATURE_ORDER}, got {feature_order!r}"
            )
        self._feature_order = FEATURE_ORDER
        self._fitted = False
        self._train_ids: tuple[str, ...] = ()
        self._impute_means: dict[str, float] = {}
        self._scale_means: dict[str, float] = {}
        self._scale_stds: dict[str, float] = {}

    @property
    def feature_order(self) -> tuple[str, str]:
        return self._feature_order

    @property
    def dtype(self) -> str:
        return OUTPUT_DTYPE

    @property
    def fitted_train_ids(self) -> tuple[str, ...]:
        return self._train_ids

    @property
    def impute_means_(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self._impute_means))

    @property
    def scale_means_(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self._scale_means))

    @property
    def scale_stds_(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self._scale_stds))

    def fit(
        self,
        train_records: Sequence[PreprocessorRecord | Mapping[str, Any]],
        *,
        held_out_ids: Sequence[str] = (),
    ) -> "ExplicitNumericPreprocessor":
        """Fit imputation means and standardization parameters strictly on training records."""
        validated = (
            list(train_records)
            if train_records and isinstance(train_records[0], PreprocessorRecord)
            else validate_preprocessing_records(train_records)  # type: ignore[arg-type]
        )

        held_out_set = set(held_out_ids)
        contaminated_ids = [
            rec.record_id
            for rec in validated
            if rec.record_id in held_out_set or rec.split in ("validation", "test")
        ]
        if contaminated_ids:
            raise PreprocessingContaminationError(
                f"Contamination rejected: held-out records {contaminated_ids} passed to fit()"
            )

        impute_means: dict[str, float] = {}
        scale_means: dict[str, float] = {}
        scale_stds: dict[str, float] = {}

        for feat in self._feature_order:
            observed = [
                getattr(rec, feat)
                for rec in validated
                if getattr(rec, feat) is not None
            ]
            if not observed:
                raise PreprocessingContractError(
                    f"Cannot fit imputer for feature {feat!r}: all training values are missing"
                )
            mean_val = float(sum(observed) / len(observed))
            imputed_col = [
                mean_val if getattr(rec, feat) is None else float(getattr(rec, feat))
                for rec in validated
            ]
            col_mean = float(sum(imputed_col) / len(imputed_col))
            variance = sum((v - col_mean) ** 2 for v in imputed_col) / len(imputed_col)
            std_val = math.sqrt(variance)
            # Zero-variance features keep finite scale=1.0 so transform stays well-defined
            scale_val = std_val if std_val > 1e-15 else 1.0

            impute_means[feat] = mean_val
            scale_means[feat] = col_mean
            scale_stds[feat] = scale_val

        self._impute_means = impute_means
        self._scale_means = scale_means
        self._scale_stds = scale_stds
        self._train_ids = tuple(rec.record_id for rec in validated)
        self._fitted = True
        return self

    def transform(
        self,
        records: Sequence[PreprocessorRecord | Mapping[str, Any]],
    ) -> TransformedBatch:
        """Read-only transform preserving numeric float64 type and ('x1', 'x2') order."""
        if not self._fitted:
            raise RuntimeError("ExplicitNumericPreprocessor must be fitted on train data before transform")
        validated = (
            list(records)
            if records and isinstance(records[0], PreprocessorRecord)
            else validate_preprocessing_records(records)  # type: ignore[arg-type]
        )

        rows: list[tuple[float, float]] = []
        ids: list[str] = []
        for rec in validated:
            transformed_row: list[float] = []
            for feat in self._feature_order:
                raw_val = getattr(rec, feat)
                filled = self._impute_means[feat] if raw_val is None else float(raw_val)
                scaled = float((filled - self._scale_means[feat]) / self._scale_stds[feat])
                transformed_row.append(scaled)
            rows.append((transformed_row[0], transformed_row[1]))
            ids.append(rec.record_id)

        return TransformedBatch(
            record_ids=tuple(ids),
            feature_order=self._feature_order,
            dtype=OUTPUT_DTYPE,
            shape=(len(rows), len(self._feature_order)),
            values=tuple(rows),
        )


def load_fixture(path: Path | str = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load and validate the explicit deterministic formula fixture."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("data_origin") != "synthetic" or data.get("is_synthetic") is not True:
        raise PreprocessingContractError("Fixture must be explicitly labeled synthetic")
    if data.get("fixture_label") != "deterministic_formula_fixture":
        raise PreprocessingContractError("Fixture must carry deterministic_formula_fixture label")
    validate_preprocessing_records(data["records"])
    return data


def _partition_splits(
    data: Mapping[str, Any],
) -> dict[str, list[PreprocessorRecord]]:
    validated = validate_preprocessing_records(data["records"])
    by_id = {r.record_id: r for r in validated}
    splits_spec = data["splits"]
    seen: set[str] = set()
    out: dict[str, list[PreprocessorRecord]] = {}
    for split_name in ("train", "validation", "test"):
        rows: list[PreprocessorRecord] = []
        for rid in splits_spec[split_name]:
            if rid not in by_id or rid in seen:
                raise PreprocessingContaminationError(
                    f"Invalid or overlapping split record_id {rid!r} in {split_name!r}"
                )
            seen.add(rid)
            rows.append(by_id[rid])
        out[split_name] = rows
    return out


def fit_scaled_ols_on_train(
    transformed_train: TransformedBatch,
    train_targets: Sequence[float],
) -> tuple[float, float, float]:
    """Fit target = w1*z1 + w2*z2 + b on scaled training matrix (z2=0 for constant x2)."""
    xs1 = [row[0] for row in transformed_train.values]
    n = len(xs1)
    y_mean = sum(train_targets) / n
    x1_mean = sum(xs1) / n
    num = sum((x - x1_mean) * (y - y_mean) for x, y in zip(xs1, train_targets))
    den = sum((x - x1_mean) ** 2 for x in xs1)
    if den <= 1e-15:
        raise PreprocessingContractError("Zero variance in scaled x1 on train split")
    w1 = num / den
    w2 = 0.0  # x2 is constant (scaled to 0.0)
    b = y_mean - w1 * x1_mean
    return float(w1), float(w2), float(b)


def run_preprocessing_pipeline(fixture: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run train-only fit, read-only transform across splits, and contamination guard verification."""
    data = dict(fixture) if fixture is not None else load_fixture()
    splits = _partition_splits(data)
    held_out_ids = [
        r.record_id for r in (splits["validation"] + splits["test"])
    ]

    preprocessor = ExplicitNumericPreprocessor().fit(
        splits["train"], held_out_ids=held_out_ids
    )
    t_train = preprocessor.transform(splits["train"])
    t_val = preprocessor.transform(splits["validation"])
    t_test = preprocessor.transform(splits["test"])

    w1, w2, b = fit_scaled_ols_on_train(
        t_train, [r.target for r in splits["train"]]
    )

    def predict(batch: TransformedBatch) -> list[float]:
        return [w1 * r[0] + w2 * r[1] + b for r in batch.values]

    val_pred = predict(t_val)
    test_pred = predict(t_test)
    val_mae = sum(abs(r.target - p) for r, p in zip(splits["validation"], val_pred)) / len(val_pred)
    test_mae = sum(abs(r.target - p) for r, p in zip(splits["test"], test_pred)) / len(test_pred)

    # Verify deliberate contamination fixture is rejected
    contam = data["deliberate_contamination_fixture"]
    by_id = {r["record_id"]: r for r in data["records"]}
    contam_rows = [by_id[rid] for rid in contam["fit_record_ids"]]
    contamination_rejected = False
    contamination_reason = ""
    try:
        ExplicitNumericPreprocessor().fit(
            contam_rows, held_out_ids=contam["held_out_record_ids"]
        )
    except PreprocessingContaminationError as exc:
        contamination_rejected = True
        contamination_reason = str(exc)

    return {
        "task_id": "R41-T035",
        "fixture_label": data["fixture_label"],
        "data_origin": "synthetic",
        "pipeline_verification_only": True,
        "fit_scope": "train_only",
        "feature_order": list(preprocessor.feature_order),
        "dtype": preprocessor.dtype,
        "fitted_parameters": {
            "train_record_ids": list(preprocessor.fitted_train_ids),
            "impute_means": dict(preprocessor.impute_means_),
            "scale_means": dict(preprocessor.scale_means_),
            "scale_stds": dict(preprocessor.scale_stds_),
        },
        "transformed_splits": {
            "train": {
                "record_ids": list(t_train.record_ids),
                "shape": list(t_train.shape),
                "dtype": t_train.dtype,
                "feature_order": list(t_train.feature_order),
                "values": [list(row) for row in t_train.values],
            },
            "validation": {
                "record_ids": list(t_val.record_ids),
                "shape": list(t_val.shape),
                "dtype": t_val.dtype,
                "feature_order": list(t_val.feature_order),
                "values": [list(row) for row in t_val.values],
                "predictions": val_pred,
                "mae": val_mae,
            },
            "test": {
                "record_ids": list(t_test.record_ids),
                "shape": list(t_test.shape),
                "dtype": t_test.dtype,
                "feature_order": list(t_test.feature_order),
                "values": [list(row) for row in t_test.values],
                "predictions": test_pred,
                "mae": test_mae,
            },
        },
        "contamination_rejected": contamination_rejected,
        "contamination_reason": contamination_reason,
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
    }
