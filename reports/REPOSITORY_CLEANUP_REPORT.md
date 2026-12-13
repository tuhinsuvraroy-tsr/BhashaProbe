# Repository Cleanup Report (2026-12-13)

**Scope:** cleanup, reorganisation and documentation of the repository after the final programme (last commit `25d33fb`).
- No experiment, result, dataset, hyperparameter, seed or metric was changed.
- No scientific conclusion was changed.
- The changes are **not committed**. Renames and deletions are staged with `git mv` and `git rm`; edits and new files are left in the working tree.

## 1. Inventory

| Category | Found |
|---|---|
| Size on disk | 40 GB `results/`, 1.7 GB `venv/`, 311 MB `backups/`, 82 MB `data/`, 37 MB `.git` |
| Git status before cleanup | clean |
| Tracked files | 878, of which 729 under `results/` |
| Code | 51 maintained Python scripts, 19 tracked legacy `src/` modules (+2 never committed, §4), 21 test files; no notebooks or shell scripts |
| Junk | 10 `__pycache__` directories, `.DS_Store`, `.pytest_cache`, one interrupted staging copy, 11 empty directories |
| Credentials | none found in tracked files (scanned for Hugging Face, OpenAI-style, AWS, GitHub tokens and private keys) |
| Hardcoded machine paths in code or configs | none |
| TODO, FIXME or placeholder code | none |

## 2. Files removed

| Path | Reason |
|---|---|
| `.DS_Store`, all `__pycache__/`, `.pytest_cache/` | OS and Python caches (already git-ignored) |
| `results/phase6/pcgrad/smoke/pcgrad/seed_42.staging-62888/` | Interrupted duplicate of the Phase 6 smoke run. Its adapter is byte-identical to the completed run's (SHA-256 `1a36bb16…`). |
| Empty directories: `results/phase4/logs`, `results/phase6/evaluation`, `data/processed/evaluation/{flores200,indicgenbench}`, and `paper_workspace/{cache,drafts,refinement,figures,final,inputs/figures}` | Empty. The PaperOrchestra directories are recreated by that tool. `results/phase6/evaluation` was already recorded as an empty leftover in `reports/audits/PHASE6_COMPLETION_AUDIT.md`. |
| `scripts/phase5/summarize_transfer.py` | Printed the original, **uncorrected** Phase 5 summary and wrote nothing. Superseded by `build_transfer_matrix.py`. |
| `scripts/phase7/transfer_decomposition.py` and its test class in `tests/phase7/test_phase7.py` | Never produced an output. It implemented the pre-final-programme decomposition, which `final_statistics.py` superseded. |

Both removed scripts remain in git history. The historical reports that name them carry a dated note.

## 3. Files moved or renamed (`git mv`; history preserved)

| From | To | Reason |
|---|---|---|
| `audit_readonly/*.md` | `reports/audits/` | Reports belong under `reports/`; the old name described a working mode, not the content |
| `reports/project_completion/` | `reports/phase7_preparation/` | The 2026-12-07 report was named "completion", but the project continued; the new name says what it covers |
| `requirements-phase3-lock.txt` | `reports/phase3/environment-lock.txt` | Historical environment record of Phase 3, stored with that phase's reports |
| `requirements-phase4-lock.txt` | `reports/phase4/environment-lock.txt` | The same, for Phase 4; it also gives `reports/phase4/` content |
| `reports/final_research_dossier/PROJECT_STATUS_AND_METHODOLOGY.md` | `docs/EXPERIMENTAL_METHODOLOGY.md` | Consolidated into the maintained documentation instead of creating a second copy |
| `reports/final_research_dossier/REPRODUCIBILITY_GUIDE.md` | `docs/REPRODUCIBILITY.md` | The same |
| `reports/final_research_dossier/FINAL_RESULTS.md` | `docs/RESULTS.md` | The same |
| `reports/final_research_dossier/SCIENTIFIC_VALIDITY_AND_LIMITATIONS.md` | `docs/LIMITATIONS.md` | The same |

- All references were updated in every Markdown file and in `scripts/make_artifact_manifest.py`: 12 files.
- Result JSON files and the dated 2026-12-07 manifests were not edited.
- One write-guard list in `scripts/phase4_repaired/p4r_common.py` still contains `audit_readonly`. It was left unchanged because Phase 4r provenance refers to that file, and its `reports` entry already protects the new location.

**Not reorganised, deliberately.** The maintained code stays in `scripts/<phase>/` rather than moving into an installable `src/bhashaprobe/` package. Every run's metadata records the script path and commit that produced it, and the Phase 5 evaluator and Phase 6 PCGrad code are cited by source hash. Moving them would break those references without improving any result.

## 4. Code changes

| Change | Files | Effect on results |
|---|---|---|
| **`.gitignore` bug fixed.** The pattern `models/` also matched `src/models/`, so `src/models/load_model.py`, imported by 7 legacy modules, had never been committed and the tracked legacy code could not run from a clone. The pattern is now `/models/`. | `.gitignore`; `src/models/` now visible to git | none |
| Docstrings and argument parsers added. These scripts ran immediately even when given `--help`. | `scripts/data/*.py` (6), `scripts/phase7/independent_verification.py`, `scripts/phase7/plot_e2_paired.py` | none |
| Overwrite guard added. The download and preparation scripts silently replaced existing data; they now stop unless given `--overwrite`, matching the rest of the project. | `download_flores.py`, `download_samanantar.py`, `download_indicgenbench.py`, `prepare_samanantar.py` | none; outputs identical |
| Unused imports removed | 6 Phase 7 scripts, 2 test files | none (statistics re-run identical, §7) |
| Two filler comments removed | `download_samanantar.py` | none |
| Status line added to superseded but provenance-relevant code | `run_phase7_training.py`, `compare_schedule_matched.py`, `build_control_data.py`, `configs/phase7/experiment_design.yaml` | none |
| Manifest defaults point to `reports/final_research_dossier/` | `make_artifact_manifest.py` | none |

**Left unchanged on purpose.** Code of Phases 4r, 5 and 6 that produced results is not touched: Phase 6 reports state byte-identity with commit `b1473b6`, and the Phase 5 `score()` function is hash-checked by a test. Its remaining cosmetic findings stay: one unused local import in `evaluate_pcgrad.py`, and a missing module docstring in `pcgrad.py`. The legacy `src/` package is also unchanged and is now documented as legacy.

**No bugs affecting results were found.** The only functional defects were the `.gitignore` pattern and the side-effecting `--help` described above.

## 5. Documentation changes

| File | Change |
|---|---|
| `README.md` | New: question, setup, experiments, main results, layout, installation, reproduction, evaluation, limitations, citation status |
| `docs/EXPERIMENTAL_METHODOLOGY.md`, `docs/RESULTS.md`, `docs/LIMITATIONS.md`, `docs/REPRODUCIBILITY.md` | Moved from the dossier (§3). Headers rewritten. `RESULTS.md` gains a summary of Phases 3–6 (§0). `REPRODUCIBILITY.md` gains the data-rebuild commands and the earlier phases (§8). |
| `docs/REPOSITORY_STRUCTURE.md`, `docs/PRESERVED_ARTIFACTS.md` | New |
| `scripts/README.md` | New index of every script with status (active / record) |
| `src/README.md` | New: marks `src/` as the legacy Phase 1–4 code and explains how to run it |
| `reports/final_research_dossier/FINAL_RESEARCH_DOSSIER.md`, `EXPERIMENT_COMPLETION_REPORT.md` | Document index and cross-references updated |
| `paper_workspace/inputs/idea.md`, `experimental_log.md` | Marked out of date. They predate the final programme and still state the matched-exposure advantage that Experiment A rejected. |
| `reports/phase7/PHASE7_DESIGN.md`, `reports/phase7_preparation/FINAL_COMPLETION_REPORT.md` | Dated status notes (superseded design; removed scripts) |

A scan of all Markdown, Python and YAML files for marketing or filler language found nothing. Comment density in the scripts is at most 6% of lines.

## 6. Dependencies

| Item | Decision |
|---|---|
| `requirements-lock.txt` | Kept unchanged. It is the exact environment of Phases 5–7, and `pip freeze` of the current venv still matches it. |
| `requirements.txt` | New. Lists the 14 third-party packages the code imports, plus `tokenizers`, `huggingface_hub` and `accelerate` (they determine model loading) and `pytest` (development), pinned to the lock versions. |
| Installed but never imported | `mlx`, `mlx-metal`, `seaborn` and `rouge_score` (with its dependencies `absl-py` and `nltk`). Left out of `requirements.txt`, but **kept in the lock file**, because they were present when the experiments ran. Nothing was uninstalled or upgraded. |
| Historical locks | Moved to `reports/phase3/` and `reports/phase4/` (§3). Phase 3 additionally had `torchaudio` and `torchvision` and lacked `peft`; Phase 4 equals the current lock minus `pytest`. |

## 7. Validation (all executed on 2026-12-13)

| Check | Result |
|---|---|
| Unit tests (`pytest`) | **143 passed**, 13 deselected. The earlier 144 minus the removed transfer-decomposition test. |
| Legacy tests (`pytest -m legacy`) | 11 passed, 5 failed: the same 5 known failures as recorded in `reports/phase7_preparation/TEST_REPORT.md` |
| Syntax | All 90 Python files compile |
| Imports | All 41 runnable scripts run `--help` cleanly; the other 8 Python files in `scripts/` are library modules. The legacy package imports with `PYTHONPATH=src`. |
| Configuration files | 5 YAML and 434 JSON/JSONL tracked files parse |
| Internal references | All relative links and backticked repository paths in every Markdown file checked. The only unresolved ones are expected: files the 2026-12-07 codebase audit *proposed* creating, a path inside the external PaperOrchestra repository, and the removed scripts named in dated reports (annotated). |
| Raw and processed data | `data/manifests/checksums.sha256` 18 / 18 OK; `data/processed/phase5/SHA256SUMS` 9 / 9 OK; token-shuffled and word-shuffled `MANIFEST.json` 6 / 6 each |
| Git-ignored artifacts | 730 / 730 exist with the recorded size, and **730 / 730 re-hash to the recorded SHA-256** (42.6 GB) |
| Final-programme status | `run_final_programme.py --list`: 70 / 70 DONE, verification ok |
| Analysis reproducibility | `final_statistics.py` re-run into a scratch directory gives a `final_statistics.json` identical to the committed one (ignoring timestamps and git fields). All four CSVs are byte-identical. |
| Large tracked files | Largest is 0.5 MB |
| Tracked-output manifest | Regenerated after this report: `reports/final_research_dossier/OUTPUT_MANIFEST.sha256` and `ARTIFACT_MANIFEST.tsv`. Verify with `shasum -a 256 -c reports/final_research_dossier/OUTPUT_MANIFEST.sha256`. |

No training or model evaluation was re-run for this cleanup.

## 8. Incident during the cleanup

To read their usage, I ran `download_flores.py` and `download_samanantar.py` with `--help`. They had no argument parser, so they started downloading:
- The FLORES script rewrote its 4 raw files.
- The Samanantar script rewrote its 2 sample files before I stopped it.
- `prepare_samanantar.py`, next in the loop, never ran.

**Consequence:** none for the data. All 18 raw files still match `data/manifests/checksums.sha256` (the downloads are deterministic), and no processed data or result was touched (all checksums verified). Only the six files' modification times changed.

**Fix:** the argument parsers and overwrite guard in §4, which make this impossible.

## 9. Remaining issues that need attention

1. **No licence.** Choosing one is the owner's decision; none was invented. Note also that Samanantar, FLORES-200 and IndicGenBench have their own licences.
2. **No `CITATION.cff`.** It needs author names and affiliation, which were not invented.
3. **The changes are not committed.** Suggested message: "Clean up and reorganise repository; add README and docs". This must include the newly visible `src/models/` files.
4. **`paper_workspace/inputs/` is out of date.** The files are marked, not rewritten, because updating them is part of the writing session. `scripts/paper/build_experimental_log.py` does not yet read the final-programme results.
5. **The PaperOrchestra tool files are kept but are not research output.** They are `reports/paperorchestra/` and `paper_workspace/inputs/template.tex` and `conference_guidelines.md`; the template and guidelines are placeholders, since no venue has been chosen. Remove them if the paper will be written another way.
6. **Unused packages in the venv** (`mlx`, `mlx-metal`, `seaborn`, `rouge_score`). They could be uninstalled from a fresh environment built from `requirements.txt`. The lock file must keep them as the historical record.
7. **Minor cosmetic findings in result-producing Phase 6 code** (§4), deliberately left unchanged.
8. **CUDA precision.** On CUDA the trainers select bfloat16, not the fp16 used for every result. A CUDA reproduction would be a different numerical configuration (stated in `README.md`).
