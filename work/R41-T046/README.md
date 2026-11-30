# Evidence Bundle — R41-T046

> **Coursework Evidence Only:** Keep `work/R41-T046/` in the coursework PR to `s-and-ai-ru-2/ML-CaPsule`, and remove `work/R41-T046/` before any later upstream PR to `Niketkumardheeryan/ML-CaPsule`.

## Summary

- **Task:** `R41-T046` — Taiwan credit default – gradient boosting (bounded CPU smoke run)
- **Student:** Khyati Chandrakar (`2601010186`)
- **Data provenance:** Synthetic 8-row fixture (`course-labs/r41-t046/fixture.csv`), explicitly labelled as pipeline verification only (not real UCI Taiwan Credit Card Default observations).

## Checks & Artifacts

- [`run_output.txt`](./run_output.txt): Verbatim output of `python3 -m unittest discover -s course-labs/r41-t046 -p "test_*.py" -v` (`Ran 7 tests`, `OK`).
- [`pipeline_output.json`](./pipeline_output.json): Structured output of `python3 course-labs/r41-t046/pipeline.py` (splits, shapes, finite losses, recorded step count `5`, labelled naive baseline).
- [`failure_check.txt`](./failure_check.txt): Verbatim output of `R41_T046_FORCE_FAILURE=1 python3 -m unittest discover -s course-labs/r41-t046 -p "test_*.py" -v` (`FAILED (failures=1)`, `EXIT_CODE=1`).
- [`results.json`](./results.json): Inputs, expected vs. actual assertions, and exact tool versions (`Python 3.14.7`, `git 2.54.0`, `Darwin 27.2.0 arm64`).
