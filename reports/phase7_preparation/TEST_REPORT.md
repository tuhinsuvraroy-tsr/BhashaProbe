# Test Report (2026-12-07; final run after the last code change)

## Commands

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
venv/bin/python -B -m pytest -v          # default suite, from the repository root
venv/bin/python -B -m pytest -m legacy   # legacy tests of the original Phase 4 code
```

Configuration: `pytest.ini` (testpaths `tests`, `-m "not legacy"`, cache disabled). The test directories are packages, and `tests/conftest.py` puts `src/` on the path for the legacy tests.

## Result

| Suite | Discovered | Passed | Failed | Skipped | Errors |
|---|---:|---:|---:|---:|---:|
| Default (root-level `pytest`) | 131 (+13 deselected legacy) | **131** | 0 | 0 | 0 |
| Legacy (`pytest -m legacy`) | 13 test functions (16 results including subtests) | 11 | **5 (known)** | 0 | 0 |

**Before this task** (export of commit `b1473b6`, root-level `pytest`): collection was interrupted by 4 import errors. With `--continue-on-collection-errors`, 34 passed and 4 errored. See `INITIAL_STATE.md`.

## Default suite by module

| Module | Tests | What it checks | Data |
|---|---:|---|---|
| `tests/phase4_repaired/test_adapter_extraction.py` (new) | 11 | adapter provenance (hash, condition, seed, base model, LoRA config); loaded weights equal the file exactly; untrained or tampered adapters rejected; representations change with an adapter and match the merged model; base CLI defaults unchanged | tiny random Qwen3 |
| `tests/phase4_repaired/test_cka.py` | 14 | CKA self-similarity, symmetry, range, invariances, stability, input validation, debiased CKA, exact bootstrap and permutation formulas | synthetic matrices |
| `tests/phase4_repaired/test_gradients.py` | 13 | repaired Phase 4 gradient extraction: parameter order, token weighting, non-zero LoRA-A, truncation policy | tiny random Qwen3 |
| `tests/phase4_repaired/test_provenance.py` | 7 | protected paths, no overwriting, staging and finalize | temp directories |
| `tests/phase5/test_evaluate_transfer.py` (new) | 17 | `score()` byte-identical to the Phase 5 version; ordered position/id records; unscorable → error; missing examples; duplicate ids; base alignment (reordering, missing rows); corpus vs per-sentence BPB formulas; paired comparison; adapter hash and metadata recording and mismatch detection; refusal to overwrite; atomic writes | synthetic scorer |
| `tests/phase6/test_compare_statistics.py` (new) | 8 | paired corpus and per-sentence Δ formulas; zero Δ for identical models; misaligned files rejected; whole-document bootstrap resampling and reproducibility; fairness report detects every mismatch; sign counting | synthetic |
| `tests/phase6/test_measure_gradients.py` | 20 | 6A gradient measurement (now importable from the root) | tiny random Qwen3 |
| `tests/test_pcgrad_training.py` | 19 | PCGrad maths; Phase 5 data-order replay; unchanged weights during per-language passes; one optimiser step per update; control equals the mixed-batch gradient; non-finite handling; no undefined names | tiny random Qwen3 |
| `tests/phase7/test_phase7.py` (new) | 22 | corpus BPB; evaluation-file validation; seed t-statistics against scipy; Holm; paired and unpaired decomposition; document bootstrap; adapter resolution by metadata (pilot and misnamed directories rejected); control data builder; Phase 7 CKA end to end (identity, alignment errors, no overwrite); outlier-dimension exclusion (an injected high-variance channel dominates CKA and excluding it restores the exact clean value; argument validation); outlier-dimension rule (flags only the injected channel, exact concentration statistic, refuses adapter representations and overwriting); comparison-B differences (exact values, zero for identical models, misalignment rejected); transfer decomposition end to end; training plan (schedule-matched budget, control slot, blocked control) | synthetic; the decomposition test reads the real FLORES evaluation **texts** only |

## Legacy tests

`tests/test_cka.py` and `tests/test_phase4_numerics.py` test the **original** Phase 4 code in `src/analysis/`, which `scripts/phase4_repaired/` replaced.
- They are kept unchanged, with no assertion weakened. Each file only gained a header that marks it `legacy`, so it is excluded from the default run.
- The 5 known failures are in `test_phase4_numerics.py`. The original `linear_cka()` does not reject non-finite values (3 subtests) or degenerate input, and its shape-error message differs from the one the test expects.
- The repaired implementation passes the equivalent checks in `tests/phase4_repaired/test_cka.py::test_input_validation`.

## What these tests do and do not show

- **No test needs the real Qwen3-4B weights.** All model tests use tiny random Qwen3 models (CPU, about 1 s).
- **Passing them shows that the code does what it is specified to do on synthetic inputs. They do not validate any experimental result.** Real-data checks are reported separately:
  - corrected evaluations: `reports/phase5/transfer_analysis.md`;
  - CKA sanity checks on real representations: `numerical_sanity_checks.csv` in the Phase 7 CKA output;
  - the near-duplicate audit;
  - the Phase 6 audit.
- **Not unit-tested:**
  - the end-to-end GPU paths of `evaluate_transfer.py main()` and `extract_representations.py main()` with the real model. These were exercised by the real runs recorded in `FINAL_COMPLETION_REPORT.md`;
  - `run_phase7_training.py --execute`. It was exercised once on real data by the comparison-B pilot (EN-only, seed 42; `reports/phase7/PHASE7_DESIGN.md` §4a).
