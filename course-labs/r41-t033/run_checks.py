#!/usr/bin/env python3
"""Offline, CPU-only, bounded check runner for course-labs/r41-t033."""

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
    BaselineContractError,
    load_fixture,
    partition_explicit_splits,
    run_baseline_comparison,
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
        "task_id": "R41-T033",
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
    result = run_baseline_comparison(fixture)

    expected_training_mean = 4.0
    expected_val_mae = 5.0
    expected_test_mae = 7.0
    if simulate_expected_mismatch:
        expected_training_mean = 6.0  # Simulated full-dataset leakage expectation

    actual_mean = result["training_mean_baseline_value"]
    actual_val_mae = result["evaluations"]["validation"]["baseline_metrics"]["mae"]
    actual_test_mae = result["evaluations"]["test"]["baseline_metrics"]["mae"]

    if not math.isclose(actual_mean, expected_training_mean, abs_tol=1e-12):
        raise AssertionError(
            f"training_mean_baseline mismatch: expected {expected_training_mean}, got {actual_mean}"
        )
    if not math.isclose(actual_val_mae, expected_val_mae, abs_tol=1e-12):
        raise AssertionError(
            f"validation baseline MAE mismatch: expected {expected_val_mae}, got {actual_val_mae}"
        )
    if not math.isclose(actual_test_mae, expected_test_mae, abs_tol=1e-12):
        raise AssertionError(
            f"test baseline MAE mismatch: expected {expected_test_mae}, got {actual_test_mae}"
        )

    # Verify overlapping split rejection
    overlap_rejected = False
    try:
        partition_explicit_splits(
            fixture["records"],
            {"train": ["r1", "r2", "r3", "r4"], "validation": ["r4", "r5"], "test": ["r6"]},
        )
    except BaselineContractError:
        overlap_rejected = True
    if not overlap_rejected:
        raise AssertionError("Overlapping split was not rejected")

    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "inputs.json").write_text(
            json.dumps(
                {
                    "task_id": "R41-T033",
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
                    "task_id": "R41-T033",
                    "data_origin": "synthetic",
                    "fixture_label": "deterministic_formula_fixture",
                    "pipeline_verification_only": True,
                    "expected": {
                        "training_mean_baseline_value": expected_training_mean,
                        "validation_baseline_mae": expected_val_mae,
                        "test_baseline_mae": expected_test_mae,
                        "linear_model_test_mae": 0.0,
                    },
                    "actual": result,
                    "overlap_rejected": overlap_rejected,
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
        "training_mean_baseline_value": actual_mean,
        "validation_baseline_mae": actual_val_mae,
        "test_baseline_mae": actual_test_mae,
        "linear_model_test_mae": result["evaluations"]["test"]["linear_model_metrics"]["mae"],
        "overlap_rejected": overlap_rejected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R41-T033 offline checks.")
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
