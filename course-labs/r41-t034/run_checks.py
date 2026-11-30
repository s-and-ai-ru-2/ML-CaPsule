#!/usr/bin/env python3
"""Offline, CPU-only, bounded check runner for course-labs/r41-t034."""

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
    MetricContractError,
    compute_r2,
    load_fixture,
    run_metric_verification,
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
        "task_id": "R41-T034",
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
    report = run_metric_verification(fixture)

    expected_anchor_mae = 2.0 / 3.0
    if simulate_expected_mismatch:
        expected_anchor_mae = 0.5  # Deliberate mutation to verify non-zero exit

    actual_anchor_mae = report["metric_anchor_verification"]["mae"]
    if not math.isclose(actual_anchor_mae, expected_anchor_mae, abs_tol=1e-12):
        raise AssertionError(
            f"Metric anchor MAE mismatch: expected {expected_anchor_mae}, got {actual_anchor_mae}"
        )

    # Verify zero-denominator raises when policy is "raise"
    zero_denom_raised = False
    try:
        compute_r2([9.0], [4.0], zero_denominator="raise")
    except MetricContractError:
        zero_denom_raised = True
    if not zero_denom_raised:
        raise AssertionError("Zero-denominator R^2 failed to raise under policy='raise'")

    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "inputs.json").write_text(
            json.dumps(
                {
                    "task_id": "R41-T034",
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
                    "task_id": "R41-T034",
                    "data_origin": "synthetic",
                    "fixture_label": "deterministic_formula_fixture",
                    "pipeline_verification_only": True,
                    "expected": {
                        "anchor_mae": expected_anchor_mae,
                        "anchor_mae_exact": "2/3",
                        "single_sample_r2_status": "undefined_zero_variance",
                        "zero_denominator_raise_verified": True,
                    },
                    "actual": report,
                    "zero_denominator_raised": zero_denom_raised,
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
        "anchor_mae": actual_anchor_mae,
        "anchor_mae_exact": report["metric_anchor_verification"]["mae_exact_fraction"],
        "crosscheck_passed": report["metric_anchor_verification"]["crosscheck_passed"],
        "zero_denominator_raised": zero_denom_raised,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run R41-T034 offline checks.")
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
