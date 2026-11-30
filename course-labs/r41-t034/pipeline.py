"""Bounded offline CPU-only regression evaluation metric verification (pure stdlib).

Task: R41-T034 (WHO life expectancy - regression: Verify the evaluation metric).

Implements and independently cross-checks regression metrics with explicit averaging
and zero-denominator semantics:
1. Primary & independent cross-check implementations for MAE, MSE, RMSE, R^2, and MAPE.
2. Explicit zero-denominator policies:
   - Empty vectors (N=0): always raises MetricContractError (zero-sample denominator).
   - R^2 when SS_tot == 0 (constant targets or single-sample split): supports
     "raise", "return_none" (explicit undefined_zero_variance status), or
     "sklearn_convention" (1.0 if SS_res == 0 else 0.0).
   - MAPE when any y_true == 0: supports "raise" or "return_none" (never silent NaN/Inf).
3. Explicit micro (sample-weighted) vs macro (unweighted per-group mean) averaging across splits.
4. Concrete metric anchor verification:
   truth=[1, 2, 3], prediction=[1, 3, 2] -> MAE = 2/3.
5. Deterministic formula fixture (r1..r4 train, r5 validation, r6 test) evaluated with
   strict train-only parameter fitting.

All synthetic datasets here are strictly for pipeline verification only and are NOT a
substitute for the WHO Life Expectancy dataset or real-world/clinical performance evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence


DEFAULT_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "deterministic_formula_fixture.json"
)
SYNTHETIC_PIPELINE_DISCLAIMER = (
    "Synthetic deterministic formula fixture results are for pipeline verification only, "
    "not evidence of WHO Life Expectancy real-world or clinical performance."
)


class MetricContractError(ValueError):
    """Raised when metric inputs or zero-denominator rules violate the evaluation contract."""


@dataclass(frozen=True)
class RegressionRecord:
    record_id: str
    x1: float
    x2: float
    target: float


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_metric_vectors(
    y_true: Sequence[Any], y_pred: Sequence[Any]
) -> tuple[list[float], list[float]]:
    if isinstance(y_true, Mapping) or isinstance(y_pred, Mapping):
        raise MetricContractError("y_true and y_pred must be sequences, not mappings")
    if len(y_true) == 0 or len(y_pred) == 0:
        raise MetricContractError(
            "Zero-denominator error: cannot compute regression metrics on empty inputs (N=0)"
        )
    if len(y_true) != len(y_pred):
        raise MetricContractError(
            f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}"
        )
    yt: list[float] = []
    yp: list[float] = []
    for idx, (t, p) in enumerate(zip(y_true, y_pred)):
        if not _is_finite_real(t):
            raise MetricContractError(f"y_true[{idx}] is not a finite real number: {t!r}")
        if not _is_finite_real(p):
            raise MetricContractError(f"y_pred[{idx}] is not a finite real number: {p!r}")
        yt.append(float(t))
        yp.append(float(p))
    return yt, yp


def compute_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Primary unweighted arithmetic mean absolute error: (1/N) * sum(|y - y_hat|)."""
    yt, yp = _validate_metric_vectors(y_true, y_pred)
    return sum(abs(t - p) for t, p in zip(yt, yp)) / len(yt)


def compute_mse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Primary unweighted mean squared error: (1/N) * sum((y - y_hat)^2)."""
    yt, yp = _validate_metric_vectors(y_true, y_pred)
    return sum((t - p) ** 2 for t, p in zip(yt, yp)) / len(yt)


def compute_rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root mean squared error: sqrt(MSE)."""
    return math.sqrt(compute_mse(y_true, y_pred))


def compute_r2(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    zero_denominator: str = "return_none",
) -> tuple[float | None, str]:
    """Compute coefficient of determination R^2 with explicit zero-denominator policy.

    Policies for SS_tot == 0 (constant y_true or single-sample evaluation):
    - "raise": raise MetricContractError
    - "return_none": return (None, "undefined_zero_variance")
    - "sklearn_convention": return (1.0 if SS_res == 0 else 0.0, "zero_variance_fallback")
    """
    if zero_denominator not in ("raise", "return_none", "sklearn_convention"):
        raise MetricContractError(f"Unknown R^2 zero_denominator policy: {zero_denominator!r}")
    yt, yp = _validate_metric_vectors(y_true, y_pred)
    y_mean = sum(yt) / len(yt)
    ss_res = sum((t - p) ** 2 for t, p in zip(yt, yp))
    ss_tot = sum((t - y_mean) ** 2 for t in yt)
    if ss_tot <= 1e-15:
        if zero_denominator == "raise":
            raise MetricContractError(
                "Zero-denominator error in R^2: SS_tot == 0 (constant or single target value)"
            )
        if zero_denominator == "return_none":
            return None, "undefined_zero_variance"
        return (1.0 if ss_res <= 1e-15 else 0.0), "zero_variance_fallback"
    return 1.0 - (ss_res / ss_tot), "ok"


def compute_mape(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    zero_denominator: str = "raise",
) -> tuple[float | None, str]:
    """Compute Mean Absolute Percentage Error with explicit zero-truth policy."""
    if zero_denominator not in ("raise", "return_none"):
        raise MetricContractError(f"Unknown MAPE zero_denominator policy: {zero_denominator!r}")
    yt, yp = _validate_metric_vectors(y_true, y_pred)
    zero_indices = [i for i, t in enumerate(yt) if abs(t) <= 1e-15]
    if zero_indices:
        if zero_denominator == "raise":
            raise MetricContractError(
                f"Zero-denominator error in MAPE: y_true is zero at indices {zero_indices}"
            )
        return None, "undefined_zero_truth"
    return sum(abs(t - p) / abs(t) for t, p in zip(yt, yp)) / len(yt), "ok"


def independent_crosscheck_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    r2_zero_denominator: str = "return_none",
    mape_zero_denominator: str = "return_none",
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute metrics via two independent formulations and assert agreement within tol."""
    yt, yp = _validate_metric_vectors(y_true, y_pred)

    # Formulation A (primary)
    mae_a = compute_mae(yt, yp)
    mse_a = compute_mse(yt, yp)
    rmse_a = compute_rmse(yt, yp)
    r2_a, r2_status = compute_r2(yt, yp, zero_denominator=r2_zero_denominator)
    mape_a, mape_status = compute_mape(yt, yp, zero_denominator=mape_zero_denominator)

    # Formulation B (independent cross-check using statistics.fmean / math.fsum / Fraction for exact rational check)
    abs_diffs = [abs(yt[i] - yp[i]) for i in range(len(yt))]
    sq_diffs = [(yt[i] - yp[i]) * (yt[i] - yp[i]) for i in range(len(yt))]
    mae_b = statistics.fmean(abs_diffs)
    mse_b = statistics.fmean(sq_diffs)
    rmse_b = math.sqrt(math.fsum(sq_diffs) / float(len(yt)))

    exact_frac_mae: str | None = None
    try:
        frac_terms = [abs(Fraction(str(t)) - Fraction(str(p))) for t, p in zip(yt, yp)]
        exact_frac_mae = str(sum(frac_terms, Fraction(0)) / len(frac_terms))
    except Exception:
        exact_frac_mae = None

    y_bar_b = statistics.fmean(yt)
    ss_res_b = math.fsum(sq_diffs)
    ss_tot_b = math.fsum((t - y_bar_b) ** 2 for t in yt)
    if ss_tot_b <= 1e-15:
        if r2_zero_denominator == "return_none":
            r2_b = None
        elif r2_zero_denominator == "sklearn_convention":
            r2_b = 1.0 if ss_res_b <= 1e-15 else 0.0
        else:
            raise MetricContractError("Zero-denominator in R^2 cross-check")
    else:
        r2_b = 1.0 - (ss_res_b / ss_tot_b)

    if any(abs(t) <= 1e-15 for t in yt):
        mape_b = None
    else:
        mape_b = statistics.fmean(abs(t - p) / abs(t) for t, p in zip(yt, yp))

    # Cross-check agreement
    for name, a_val, b_val in (
        ("mae", mae_a, mae_b),
        ("mse", mse_a, mse_b),
        ("rmse", rmse_a, rmse_b),
        ("r2", r2_a, r2_b),
        ("mape", mape_a, mape_b),
    ):
        if (a_val is None) != (b_val is None):
            raise MetricContractError(f"Cross-check mismatch in {name} nullability")
        if a_val is not None and b_val is not None and not math.isclose(a_val, b_val, abs_tol=tol):
            raise MetricContractError(
                f"Cross-check disagreement for {name}: primary={a_val} vs reference={b_val}"
            )

    return {
        "n": len(yt),
        "mae": mae_a,
        "mae_crosscheck": mae_b,
        "mae_exact_fraction": exact_frac_mae,
        "mse": mse_a,
        "mse_crosscheck": mse_b,
        "rmse": rmse_a,
        "rmse_crosscheck": rmse_b,
        "r2": r2_a,
        "r2_status": r2_status,
        "mape": mape_a,
        "mape_status": mape_status,
        "crosscheck_passed": True,
    }


def compute_grouped_mae_averaging(
    group_vectors: Mapping[str, tuple[Sequence[float], Sequence[float]]],
) -> dict[str, Any]:
    """Explicitly contrast micro (sample-weighted) vs macro (unweighted per-group) MAE."""
    if not group_vectors:
        raise MetricContractError("group_vectors must not be empty")

    per_group: dict[str, dict[str, float]] = {}
    total_abs_error = 0.0
    total_samples = 0
    for group_name, (yt, yp) in group_vectors.items():
        v_t, v_p = _validate_metric_vectors(yt, yp)
        group_mae = compute_mae(v_t, v_p)
        per_group[group_name] = {"n": float(len(v_t)), "mae": group_mae}
        total_abs_error += sum(abs(t - p) for t, p in zip(v_t, v_p))
        total_samples += len(v_t)

    micro_mae = total_abs_error / total_samples
    macro_mae = sum(entry["mae"] for entry in per_group.values()) / len(per_group)
    return {
        "averaging_definitions": {
            "micro_mae": "Total absolute error summed across all groups divided by total sample count.",
            "macro_mae": "Unweighted arithmetic mean of per-group MAE values.",
        },
        "per_group": per_group,
        "micro_mae": micro_mae,
        "macro_mae": macro_mae,
    }


def load_fixture(path: Path | str = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load and validate the explicit deterministic formula fixture."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("data_origin") != "synthetic" or data.get("is_synthetic") is not True:
        raise MetricContractError("Fixture must be explicitly labeled synthetic")
    if data.get("fixture_label") != "deterministic_formula_fixture":
        raise MetricContractError("Fixture must carry deterministic_formula_fixture label")
    return data


def _validate_records_and_splits(
    data: Mapping[str, Any],
) -> dict[str, list[RegressionRecord]]:
    records_raw = data["records"]
    by_id: dict[str, RegressionRecord] = {}
    for idx, raw in enumerate(records_raw):
        rid = raw.get("record_id")
        if not isinstance(rid, str) or not rid or rid in by_id:
            raise MetricContractError(f"Invalid or duplicate record_id at index {idx}: {rid!r}")
        for f in ("x1", "x2", "target"):
            if not _is_finite_real(raw.get(f)):
                raise MetricContractError(f"Record {rid!r} field {f!r} must be finite numeric")
        by_id[rid] = RegressionRecord(
            record_id=rid,
            x1=float(raw["x1"]),
            x2=float(raw["x2"]),
            target=float(raw["target"]),
        )

    splits_spec = data["splits"]
    seen: set[str] = set()
    splits: dict[str, list[RegressionRecord]] = {}
    for split_name in ("train", "validation", "test"):
        ids = splits_spec[split_name]
        rows: list[RegressionRecord] = []
        for rid in ids:
            if rid not in by_id or rid in seen:
                raise MetricContractError(f"Invalid or overlapping split record_id {rid!r}")
            seen.add(rid)
            rows.append(by_id[rid])
        splits[split_name] = rows
    return splits


def fit_train_ols(train_rows: Sequence[RegressionRecord]) -> tuple[float, float]:
    """Fit target = w1 * x1 + w2 * x2 strictly on training rows."""
    s11 = sum(r.x1 * r.x1 for r in train_rows)
    s12 = sum(r.x1 * r.x2 for r in train_rows)
    s22 = sum(r.x2 * r.x2 for r in train_rows)
    t1 = sum(r.x1 * r.target for r in train_rows)
    t2 = sum(r.x2 * r.target for r in train_rows)
    det = s11 * s22 - s12 * s12
    if abs(det) <= 1e-12:
        raise MetricContractError("Singular training design matrix")
    return (s22 * t1 - s12 * t2) / det, (s11 * t2 - s12 * t1) / det


def run_metric_verification(fixture: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run anchor verification, train/val/test metric cross-check, and micro/macro comparison."""
    data = dict(fixture) if fixture is not None else load_fixture()
    anchor = data["metric_anchor"]
    anchor_metrics = independent_crosscheck_metrics(
        anchor["truth"], anchor["prediction"], r2_zero_denominator="return_none"
    )

    splits = _validate_records_and_splits(data)
    w1, w2 = fit_train_ols(splits["train"])
    train_mean = sum(r.target for r in splits["train"]) / len(splits["train"])

    split_reports: dict[str, Any] = {}
    baseline_group_vectors: dict[str, tuple[list[float], list[float]]] = {}
    for split_name in ("train", "validation", "test"):
        rows = splits[split_name]
        yt = [r.target for r in rows]
        yp_ols = [w1 * r.x1 + w2 * r.x2 for r in rows]
        yp_base = [train_mean for _ in rows]
        split_reports[split_name] = {
            "record_ids": [r.record_id for r in rows],
            "ols_metrics": independent_crosscheck_metrics(
                yt, yp_ols, r2_zero_denominator="return_none"
            ),
            "training_mean_baseline_metrics": independent_crosscheck_metrics(
                yt, yp_base, r2_zero_denominator="return_none"
            ),
        }
        if split_name in ("validation", "test"):
            baseline_group_vectors[split_name] = (yt, yp_base)

    # Also include an uneven-size synthetic grouping to illustrate micro != macro averaging
    uneven_averaging = compute_grouped_mae_averaging(
        {
            "train_baseline": (
                [r.target for r in splits["train"]],
                [train_mean for _ in splits["train"]],
            ),
            "validation_baseline": baseline_group_vectors["validation"],
            "test_baseline": baseline_group_vectors["test"],
        }
    )

    return {
        "task_id": "R41-T034",
        "fixture_label": data["fixture_label"],
        "data_origin": "synthetic",
        "pipeline_verification_only": True,
        "metric_anchor_verification": anchor_metrics,
        "train_only_ols_weights": [w1, w2],
        "training_mean_baseline": train_mean,
        "split_evaluations": split_reports,
        "micro_vs_macro_averaging": uneven_averaging,
        "disclaimer": SYNTHETIC_PIPELINE_DISCLAIMER,
    }
