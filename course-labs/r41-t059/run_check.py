"""Verification runner for R41-T059 that saves evidence to work/R41-T059/."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT_DIR / "work" / "R41-T059"

sys.path.insert(0, str(LAB_DIR))
from pipeline import load_fixture, permute_record_delivery_order, run_forecast_pipeline  # noqa: E402


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture()
    permuted = permute_record_delivery_order(fixture["records"], seed=42)

    canonical_result = run_forecast_pipeline(fixture["records"])
    permuted_result = run_forecast_pipeline(permuted)

    unittest_cmd = [
        sys.executable,
        "-m",
        "unittest",
        "discover",
        "-s",
        "course-labs/r41-t059",
        "-p",
        "test_*.py",
        "-v",
    ]
    proc = subprocess.run(unittest_cmd, cwd=ROOT_DIR, capture_output=True, text=True)

    mutated_cmd = [
        sys.executable,
        "-c",
        (
            "import sys; sys.path.insert(0, 'course-labs/r41-t059'); "
            "from pipeline import run_forecast_pipeline; "
            "r = run_forecast_pipeline(); "
            "assert r['test']['predicted_values'] == [0.0, 0.0], 'Deliberate mismatch'"
        ),
    ]
    mutated_proc = subprocess.run(mutated_cmd, cwd=ROOT_DIR, capture_output=True, text=True)

    (WORK_DIR / "inputs.json").write_text(
        json.dumps({"canonical_fixture": fixture, "permuted_delivery_records": permuted}, indent=2) + "\n",
        encoding="utf-8",
    )

    expected_vs_actual = {
        "task_id": "R41-T059",
        "pipeline_verification_only": True,
        "expected": {
            "aligned_record_ids": canonical_result["aligned_record_ids"],
            "permuted_matches_canonical": True,
            "test_predictions": canonical_result["test"]["predicted_values"],
        },
        "actual": {
            "canonical": canonical_result,
            "permuted_after_alignment": permuted_result,
            "exact_match": canonical_result == permuted_result,
        },
        "checks": {
            "unittest_returncode": proc.returncode,
            "deliberate_mismatch_exited_nonzero": mutated_proc.returncode != 0,
            "deliberate_mismatch_returncode": mutated_proc.returncode,
        },
    }
    (WORK_DIR / "expected_vs_actual.json").write_text(
        json.dumps(expected_vs_actual, indent=2) + "\n", encoding="utf-8"
    )

    tool_versions = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": "Python standard library only (offline, CPU-only)",
    }
    (WORK_DIR / "tool_versions.json").write_text(
        json.dumps(tool_versions, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "unittest_command": " ".join(unittest_cmd),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "deliberate_mismatch_exited_nonzero": mutated_proc.returncode != 0,
    }
    (WORK_DIR / "check_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr)

    if proc.returncode != 0 or mutated_proc.returncode == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
