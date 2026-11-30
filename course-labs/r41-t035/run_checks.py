#!/usr/bin/env python3
"""Offline, CPU-only, bounded check runner for course-labs/r41-t035."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from pipeline import (
    FEATURE_ORDER,
    OUTPUT_DTYPE,
    load_fixture,
    run_preprocessing_pipeline,
)


def collect_tool_versions() -> dict[str, Any]:
    git_branch = "unknown"
    git_head = "unknown"
    try:
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        pass

    optional_packages: dict[str, str] = {}
    for pkg in ("numpy", "scikit-learn", "sklearn", "pandas"):
        try:
            mod = __import__(pkg)
            optional_packages[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            optional_packages[pkg] = "not_installed (pure stdlib used)"

    return {
        "task_id": "R41-T035",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "runtime_mode": "offline_cpu_only_pure_python_stdlib",
        "optional_packages": optional_packages,
        "git": {"branch": git_branch, "head": git_head},
    }


def run_all_checks(
    *, evidence_dir: Path | None = None, simulate_expected_mismatch: bool = False
) -> dict[str, Any]:
    fixture = load_fixture()
    result = run_preprocessing_pipeline(fixture)

    expected_train_x1_mean = 1.5
    expected_train_x1_std = math.sqrt(1.25)
    expected_val_scaled_x1 = 2.5 / expected_train_x1_std
    if simulate_expected_mismatch:
        expected_train_x1_mean = 2.5  # Deliberate contaminated 6-row mean to verify non-zero exit

    actual_x1_mean = result["fitted_parameters"]["scale_means"]["x1"]
    actual_val_x1 = result["transformed_splits"]["validation"]["values"][0][0]
    if not math.isclose(actual_x1_mean, expected_train_x1_mean, abs_tol=1e-12):
        raise AssertionError(
            f"Train-only scale mean mismatch: expected {expected_train_x1_mean}, got {actual_x1_mean}"
        )
    if not math.isclose(actual_val_x1, expected_val_scaled_x1, abs_tol=1e-12):
        raise AssertionError(
            f"Validation scaled x1 mismatch: expected {expected_val_x1}, got {actual_val_x1}"
        )
    if not result["contamination_rejected"]:
        raise AssertionError("Deliberate contamination fixture was not rejected")
    if result["dtype"] != OUTPUT_DTYPE or tuple(result["feature_order"]) != FEATURE_ORDER:
        raise AssertionError("Dtype or feature order contract failed")

    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "inputs.json").write_text(
            json.dumps(
                {
                    "task_id": "R41-T035",
                    "data_origin": "synthetic",
                    "fixture_label": "deterministic_formula_fixture",
                    "pipeline_verification_only": True,
                    "literal_fixture": fixture,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (evidence_dir / "expected_vs_actual.json").write_text(
            json.dumps(
                {
                    "task_id": "R41-T035",
                    "data_origin": "synthetic",
                    "fixture_label": "deterministic_formula_fixture",
                    "pipeline_verification_only": True,
                    "expected": {
                        "train_x1_mean": expected_train_x1_mean,
                        "train_x1_std": expected_train_x1_std,
                        "validation_scaled_x1": expected_val_scaled_x1,
                        "dtype": OUTPUT_DTYPE,
                        "feature_order": list(FEATURE_ORDER),
                        "contamination_rejected": True,
                    },
                    "actual": result,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (evidence_dir / "tool_versions.json").write_text(
            json.dumps(collect_tool_versions(), indent=2) + "\n",
            encoding="utf-8",
        )

    return {
        "status": "passed",
        "train_x1_mean": actual_x1_mean,
        "validation_scaled_x1": actual_val_x1,
        "dtype": result["dtype"],
        "feature_order": result["feature_order"],
        "contamination_rejected": result["contamination_rejected"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R41-T035 offline checks.")
    parser.add_argument("--evidence-dir", type=Path, default=None)
    parser.add_argument("--simulate-expected-mismatch", action="store_true")
    args = parser.parse_args(argv)

    try:
        summary = run_all_checks(
            evidence_dir=args.evidence_dir,
            simulate_expected_mismatch=args.simulate_expected_mismatch,
        )
    except Exception as exc:
        print(f"CHECK FAILED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print(f"CHECKS PASSED: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
