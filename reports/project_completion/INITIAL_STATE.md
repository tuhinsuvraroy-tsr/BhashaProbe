# Initial Repository State (2026-12-07, before this completion task)

This was recorded at the start of the task, before any file was changed. Sizes are disk usage.

## Git

| Item | State |
|---|---|
| Branch | `main` |
| HEAD | `b1473b6` "first commit" (2026-12-07 16:49 IST, by the user), on top of `54802fb` "Snapshot before Phase 5 implementation" |
| Working tree | clean (`git status --short` empty) |
| Remote | `origin` → `github.com/tuhinsuvraroy-tsr/BhashaProbe.git`; no remote-tracking branch fetched locally |
| Tracked files | 249 (code, configs, tests, audits, small result metadata), filtered by `.gitignore` |
| Untracked research source | none: `scripts/phase4_repaired`, `scripts/phase5`, `scripts/phase6`, `configs/phase6` and the tests were all in `b1473b6` |

**Provenance gap (still present).** Every Phase 4-repaired, Phase 6A and Phase 6B/6C metadata file records `git.commit = 54802fb`, which does not contain the code. The code was first committed in `b1473b6`. The Phase 6 code files in that commit are byte-identical to the files used (see `reports/phase6/PHASE6_RUN_MANIFEST.json`).

## Directories

| Directory | Size | Contents |
|---|---:|---|
| `results/phase3` | 0.7 MB | baseline metrics and predictions |
| `results/phase4` | 287 MB | original Phase 4 outputs (known flaws), including a 139 MB representation backup |
| `results/phase4_repaired` | 1.1 GB | **base-model representations** (`representations/flores_dev_n997`, 3 × 360 MB) and **CKA** (`cka/flores_dev_n997`), run by the user on 2026-12-07 (01:30 and 01:32 IST) |
| `results/phase5` | 582 MB | 12 training runs (+4 extra pilot/100k directories), evaluations (`adapters_full`, `midrun_full`, `base`, `pilot`) and the user's re-runs `adapters_full_corrected/`, `midrun_full_corrected/` (EN seed 42) |
| `results/phase6` | 281 MB | 6A gradients; 6 PCGrad/control runs; 6 evaluations and the comparison; smoke-run leftovers; one empty `results/phase6/evaluation/` |
| `backups` | 311 MB | `phase5_results_backup_20261201_2325.tar.gz` |
| `data` | 68 MB | raw and processed datasets (not tracked) |
| `venv` | 1.7 GB | Python 3.14.6 environment (not tracked) |

Free disk: 79 GiB.

## Experiments: status at start

| Experiment | Status at start |
|---|---|
| Phase 5 training (12 runs) | complete |
| Phase 5 evaluations, 12 final + 9 mid-run | files present; **EN seed-42 final scored the 20k pilot adapter** and the EN seed-42 mid-run likely the 6.7k pilot checkpoint (Phase 6 audit). The evaluator recorded no adapter path. |
| User's EN seed-42 corrected re-runs | present (`adapters_full_corrected/`, `midrun_full_corrected/`), produced with the original evaluator, so the adapter path and hash are not recorded |
| Phase 5 transfer matrix | not saved (`summarize_transfer.py` only prints to the screen) |
| Phase 4 repaired gradients | not run |
| Phase 4 repaired base representations + CKA | **complete**: 997 sentences, 37 hidden states × 2560, FP32 pooling, hashes recorded; CKA with 1,000 article bootstraps and 1,000 permutations |
| Representations from Phase 5 adapters | not possible: the extractor had no adapter option |
| Phase 6A, 6B, 6C | complete (see the Phase 6 audit) |
| Phase 6 README / results report | missing |
| Phase 7 | nothing existed (`scripts/phase7`, `configs/phase7`, `tests/phase7`, `reports/phase7` absent) |
| Near-duplicate audit | missing (only an exact-match audit existed: `reports/data_quality/leakage/summary.json`) |

## Tests at start

Root-level `venv/bin/python -B -m pytest`, run on an export of `b1473b6`: **collection interrupted by 4 import errors.** With `--continue-on-collection-errors`: 34 passed, 4 errors.

| Module | Problem |
|---|---|
| `tests/phase6/test_measure_gradients.py` | `from _helpers import …` only works from inside `tests/phase6/` |
| `tests/test_pcgrad_training.py` | `_helpers` name clash between `tests/phase4_repaired` and `tests/phase6` |
| `tests/test_cka.py`, `tests/test_phase4_numerics.py` | legacy tests import `analysis.*` from `src/`, which is not on the path; when run with `PYTHONPATH=src`, 5 of 13 fail (the original `linear_cka` lacks input validation) |

## PaperOrchestra

Not installed: `~/paper-orchestra` and `~/.claude/skills/` did not exist.
