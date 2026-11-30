# Evidence Bundle — R41-T048

> **Coursework Evidence Only:** Keep `work/R41-T048/` in the coursework PR to `s-and-ai-ru-2/ML-CaPsule`, and remove `work/R41-T048/` before any later upstream PR to `Niketkumardheeryan/ML-CaPsule`.

## Summary

- **Task:** `R41-T048` — Medical insurance costs – regression (error-analysis example)
- **Student:** Khyati Chandrakar (`2601010186`)
- **Data provenance:** 6-row deterministic formula fixture (`course-labs/r41-t048/fixture.csv`, `target = 2 * x1 + 1`), explicitly labelled as pipeline verification only (not real medical insurance data).

## Checks & Artifacts

- [`run_output.txt`](./run_output.txt): Verbatim output of `python3 -m unittest discover -s course-labs/r41-t048 -p "test_*.py" -v` (`Ran 6 tests`, `OK`).
- [`pipeline_output.json`](./pipeline_output.json): Structured JSON output of `python3 course-labs/r41-t048/pipeline.py` (clean baseline with `0` errors and injected-error report flagging `r6` only with matching aggregate counts).
- [`failure_check.txt`](./failure_check.txt): Verbatim output of `R41_T048_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t048 -p "test_*.py" -v` (`FAILED (failures=1)`, `EXIT_CODE=1`).
- [`results.json`](./results.json): Inputs, expected vs. actual assertions, and exact tool versions (`Python 3.14.7`, `git 2.54.0`, `Darwin 27.2.0 arm64`).
