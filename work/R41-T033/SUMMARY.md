# Verification Evidence — R41-T033

- **Task:** `R41-T033` (`Palmer penguins – logistic regression` minimal regression baseline comparison)
- **Branch:** `R41-T033`
- **Pipeline Verification Notice:** All inputs and metrics in this directory are **synthetic** (`deterministic_formula_fixture`) and verify pipeline behavior only; they are not real Palmer Penguins data, real-world, or clinical performance evidence.
- **Upstream Cleanup Note:** Per task instructions, remove `work/R41-T033/` from any later upstream branch while keeping it on the organization fork PR branch `R41-T033` for review.

## Saved Evidence Artifacts

- [`inputs.json`](inputs.json): Literal 6-row deterministic formula fixture (`x1=[0..5], x2=1, target=2*x1+1`) with `r1..r4` train, `r5` validation, and `r6` test.
- [`expected_vs_actual.json`](expected_vs_actual.json): `TrainingMeanBaseline` (`4.0` from `r1..r4`, validation MAE `5.0`, test MAE `7.0`) vs `SimpleTrainLinearModel` (validation/test MAE `0.0`), plus split-overlap rejection.
- [`tool_versions.json`](tool_versions.json): Offline Python runtime (`3.14.7`), CPU/OS platform, optional package availability (`pure stdlib used`), and git revision metadata.
- [`check_run_output.txt`](check_run_output.txt): Captured output from `unittest` (`Ran 5 tests`, exit `0`), `run_checks.py` (exit `0`), and `--simulate-expected-mismatch` (exit `1`).
