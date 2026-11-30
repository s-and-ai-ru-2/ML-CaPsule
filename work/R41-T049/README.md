# Evidence Bundle — R41-T049

> **Coursework Evidence Only:** Keep `work/R41-T049/` in the coursework PR to `s-and-ai-ru-2/ML-CaPsule`, and remove `work/R41-T049/` before any later upstream PR to `Niketkumardheeryan/ML-CaPsule`.

## Summary

- **Task:** `R41-T049` — Avocado prices – regression (robustness / input perturbation fixture)
- **Student:** Khyati Chandrakar (`2601010186`)
- **Data provenance:** 6-row deterministic formula fixture (`course-labs/r41-t049/fixture.csv`, `target = 2 * x1 + 1`), explicitly labelled as pipeline verification only (not real avocado prices data; does not claim broad adversarial robustness).

## Checks & Artifacts

- [`run_output.txt`](./run_output.txt): Verbatim output of `python3 -m unittest discover -s course-labs/r41-t049 -p "test_*.py" -v` (`Ran 5 tests`, `OK`).
- [`pipeline_output.json`](./pipeline_output.json): Structured JSON output of `python3 course-labs/r41-t049/pipeline.py` (ID-aligned record-order perturbation invariance `max_diff=0.0`, chronological split preservation, and rejected unsupported inputs).
- [`failure_check.txt`](./failure_check.txt): Verbatim output of `R41_T049_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t049 -p "test_*.py" -v` (`FAILED (failures=1)`, `EXIT_CODE=1`).
- [`results.json`](./results.json): Inputs, expected vs. actual assertions, and exact tool versions (`Python 3.14.7`, `git 2.54.0`, `Darwin 27.2.0 arm64`).
