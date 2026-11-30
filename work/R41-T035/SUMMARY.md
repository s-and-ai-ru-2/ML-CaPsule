# Verification Evidence — R41-T035

- **Task:** `R41-T035` (`World happiness report – EDA + regression` explicit train-only preprocessing)
- **Branch:** `R41-T035`
- **Pipeline Verification Notice:** All inputs and metrics in this directory are **synthetic** (`deterministic_formula_fixture`) and verify pipeline behavior only; they are not real World Happiness Report data, real-world, or clinical performance evidence.
- **Upstream Cleanup Note:** Per task instructions, remove `work/R41-T035/` from any later upstream branch while keeping it on the organization fork PR branch `R41-T035` for review.

## Saved Evidence Artifacts

- [`inputs.json`](inputs.json): Literal 6-row deterministic formula fixture (`x1=[0..5], x2=1, target=2*x1+1`, `r1..r4` train, `r5` validation, `r6` test) plus deliberate contamination fixture.
- [`expected_vs_actual.json`](expected_vs_actual.json): Train-only fitted imputation/scaling parameters, transformed `float64` batches (`feature_order=["x1", "x2"]`, shapes `(4,2)/(1,2)/(1,2)`), and contamination rejection confirmation.
- [`tool_versions.json`](tool_versions.json): Offline Python runtime (`3.14.7`), CPU/OS platform, optional package availability (`pure stdlib used`), and git revision metadata.
- [`check_run_output.txt`](check_run_output.txt): Captured output from `unittest` (`Ran 6 tests`, exit `0`), `run_checks.py` (exit `0`), and `--simulate-expected-mismatch` (exit `1`).
