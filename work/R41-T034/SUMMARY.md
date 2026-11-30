# Verification Evidence — R41-T034

- **Task:** `R41-T034` (`WHO life expectancy – regression` evaluation metric verification & cross-check)
- **Branch:** `R41-T034`
- **Pipeline Verification Notice:** All inputs and metrics in this directory are **synthetic** (`deterministic_formula_fixture`) and verify pipeline behavior only; they are not real WHO Life Expectancy data, real-world, or clinical performance evidence.
- **Upstream Cleanup Note:** Per task instructions, remove `work/R41-T034/` from any later upstream branch while keeping it on the organization fork PR branch `R41-T034` for review.

## Saved Evidence Artifacts

- [`inputs.json`](inputs.json): Literal 6-row deterministic formula fixture (`x1=[0..5], x2=1, target=2*x1+1`, `r1..r4` train, `r5` validation, `r6` test) and concrete metric anchor (`truth=[1,2,3], prediction=[1,3,2]`).
- [`expected_vs_actual.json`](expected_vs_actual.json): Independent cross-checked `MAE = 2/3` (`0.6666666666666666`), explicit zero-denominator `R^2` / `MAPE` behavior, micro vs macro averaging, and split metrics.
- [`tool_versions.json`](tool_versions.json): Offline Python runtime (`3.14.7`), CPU/OS platform, optional package availability (`pure stdlib used`), and git revision metadata.
- [`check_run_output.txt`](check_run_output.txt): Captured output from `unittest` (`Ran 6 tests`, exit `0`), `run_checks.py` (exit `0`), and `--simulate-expected-mismatch` (exit `1`).
