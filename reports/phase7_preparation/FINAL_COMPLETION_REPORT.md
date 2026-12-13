# BhashaProbe: Final Completion Report

> **Note (2026-12-13):** record of the repository on 2026-12-07; paths were updated for the later reorganisation (`reports/REPOSITORY_CLEANUP_REPORT.md`). Two scripts it names were later removed unused: `scripts/phase5/summarize_transfer.py` (printed the uncorrected summary; superseded by `build_transfer_matrix.py`) and `scripts/phase7/transfer_decomposition.py` (never produced output; superseded by `final_statistics.py`). Both remain in git history.

*Research completion, Phase 7 preparation and PaperOrchestra integration. Date: 2026-12-07.*

- **Scope:** no research paper or manuscript was written.
- **Evidence standard:** every number below comes from a file named next to it. "Ran" means it was executed on real data. "Tested" means it passed synthetic unit tests only.
- **Commits made in this task:** `ed3c0e3`, `3ef9692`, the commit that adds this report (`git log -1 -- reports/phase7_preparation/FINAL_COMPLETION_REPORT.md`). Nothing was pushed.

## Checklist

| # | Item | Status | Evidence / reason |
|---|---|---|---|
| 1 | Initial inventory | COMPLETE | `reports/phase7_preparation/INITIAL_STATE.md` |
| 2 | Phase 5 EN seed-42 evaluation corrected, with provenance | COMPLETE | `results/phase5/evaluation/corrected_provenance/en_seed42_{final,midrun}_summary.json`; §3 |
| 3 | HI seed-42 provenance ambiguity (100k vs 200k run) resolved | COMPLETE | `…/corrected_provenance/hi_seed42_{final,midrun}_summary.json`; byte-identical to the originals |
| 4 | Evaluator hardened: adapter path and hash, revision, config, no overwrite, explicit alignment, fail loudly, count check | COMPLETE | `scripts/phase5/evaluate_transfer.py`; 17 tests in `tests/phase5/test_evaluate_transfer.py` |
| 5 | Persisted transfer matrix and analysis | COMPLETE | `reports/phase5/transfer_matrix.{csv,json}`, `reports/phase5/transfer_analysis.md` |
| 6 | Phase 4-repaired base representations and CKA verified | COMPLETE | hashes re-checked; Phase 7 code reproduces all 111 base CKA values exactly; §5 |
| 7 | Adapter loading for representation extraction | COMPLETE | `scripts/phase4_repaired/extract_representations.py --adapter-dir`; 11 tests; exercised on 12 real adapters |
| 8 | Adapter representations, seeds 42 / 123 / 2026 | COMPLETE | `results/phase7/representations/<condition>/seed_<seed>/` |
| 9 | Adapter CKA analysis: cross-language, change vs base, base vs adapter, bootstrap, permutation null, debiased | COMPLETE | `results/phase7/cka/`, `reports/phase7/cka_analysis.md` |
| 10 | Pooling sensitivity (`[EOS]` marker included) | COMPLETE | `results/phase7/representations_pooling_sensitivity/base_include_marker`, `results/phase7/cka/pooling_sensitivity/` |
| 11 | Outlier-dimension sensitivity (new; found during this task) | COMPLETE | `scripts/phase7/outlier_dimensions.py`, `--exclude-dims`; §5–6 |
| 12 | Root-level pytest works; legacy tests explained | COMPLETE | 131 passed; legacy: 11 passed, 5 known failures; `reports/phase7_preparation/TEST_REPORT.md` |
| 13 | Phase 6 results, limitations, README, run manifest | COMPLETE | `reports/phase6/`, `scripts/phase6/README.md` |
| 14 | Phase 6 peak memory | NOT APPLICABLE | Not measured at run time and cannot be recovered. Recorded as "not measured". |
| 15 | Near-duplicate / leakage audit | COMPLETE | `reports/data_integrity/near_duplicate_audit.md` |
| 16 | Cross-lingual (translation-level) contamination check | DEFERRED | Needs an embedding-based cross-lingual search. Does not block Phase 7. |
| 17 | Git commits with explicit paths and recorded hashes | COMPLETE | §10 |
| 18 | PaperOrchestra installed in `~/paper-orchestra`, isolated venv, 10/10 skills linked | COMPLETE | `reports/paperorchestra/INSTALLATION_REPORT.md` |
| 19 | PaperOrchestra smoke test | COMPLETE (one known gap) | 163 bundled tests pass; helpers OK; `check_tex_packages.py` fails because no TeX is installed |
| 20 | TeX distribution for PDF compilation | BLOCKED | Needs a system install (MacTeX or BasicTeX); not needed until a writing session |
| 21 | Paper workspace inputs | COMPLETE | `paper_workspace/inputs/`; `validate_inputs.py` passes; §13 |
| 22 | Conference guidelines and template | BLOCKED (placeholder) | No venue chosen. That is your decision. |
| 23 | Verified bibliography | DEFERRED | `refs.bib` is intentionally empty; no literature review was done |
| 24 | Phase 7 design | COMPLETE | `reports/phase7/PHASE7_DESIGN.md`, `configs/phase7/` |
| 25 | Phase 7 infrastructure: configs, scripts, tests | COMPLETE | `scripts/phase7/`, 22 tests in `tests/phase7/` |
| 26 | Word-shuffled diagnostic control data | COMPLETE | `data/processed/phase7/word_shuffled/` (manifest with hashes) |
| 27 | Domain-matched unrelated-language control | BLOCKED | Needs a download and your choice of language (recommended: Tamil) |
| 28 | Phase 7 lightweight pilot (comparison B, EN-only, seed 42) | COMPLETE (1 run) | `results/phase7/training/schedule_matched/en/en/seed_42/`, `results/phase7/evaluation/B/`; `reports/phase7/PHASE7_DESIGN.md` §4a |
| 29 | Full Phase 7 runs | DEFERRED | Need your decisions on seed count, run order and the control (§15) |
| 30 | Final validation and SHA-256 manifests | COMPLETE | §10; `reports/phase7_preparation/ARTIFACT_MANIFEST.tsv`, `OUTPUT_MANIFEST.sha256` |
| 31 | Research paper | NOT APPLICABLE | Not written, by instruction |

## Success criteria of the task

| # | Criterion | Met? | Where |
|---|---|---|---|
| 1 | Phase 5 evaluation error corrected and transfer matrix regenerated | yes | §3–4 |
| 2 | Repaired Phase 4 CKA executed and validated | yes: run by you, verified and reproduced exactly here | §5 |
| 3 | Adapter representation extraction implemented and tested | yes: 11 tests and 12 real runs | §6 |
| 4 | Root-level test suite works and failures are explained | yes: 131 pass; 5 legacy failures explained | §7 |
| 5 | Phase 6 results and limitations documented | yes | §8 |
| 6 | Research code committed with correct provenance | yes: code committed before the runs that used it, from `ed3c0e3` onward; earlier gaps documented | §10 |
| 7 | Data-integrity risks documented | yes | §9 |
| 8 | PaperOrchestra installed in `~/paper-orchestra` | yes | §11 |
| 9 | All installable skills in `~/.claude/skills/` | yes, 10/10 | §11 |
| 10 | Deterministic helper smoke tests pass | yes, except the TeX probe (no TeX installed) | §12 |
| 11 | Paper workspace initialised with evidence-grounded inputs | yes; venue and bibliography deliberately left open | §13 |
| 12 | Detailed, reproducible Phase 7 plan and infrastructure | yes, plus one pilot | §14 |
| 13 | No research paper or manuscript drafted | yes: none was written | — |

## 1. Executive Summary

**Phase 5 corrections:**
- **EN-only seed 42 was the only wrong result.** Its original evaluation scored the 20k-token pilot adapter. The corrected evaluation records the adapter path and hash: gain on EN 0.197 instead of 0.085. It matches your re-run exactly.
- **HI-only seed 42 had a possible mix-up with a neighbouring 100k-token run.** The originals turn out to be byte-identical to a provenance-recording re-evaluation, so they stand.
- **The transfer matrix is now saved** with a status for each row, seed-level statistics and cross-checks. No uncertain rows remain.
- **Main result:** every training condition improves every language. HI-only and BN-only training improve EN by about 75% as much as EN-only training does.

**Representation geometry (12 adapter runs and the base model):**
- **Extraction and the full CKA analysis ran.**
- **Measurement problem:** one outlier hidden dimension (4) dominates English linear CKA at hidden states 17–33, through 5 of the 997 sentences. It drives most of the base model's "HI–BN ≫ EN–HI" gap: 0.65 vs 0.45, which becomes 0.67 vs 0.63 without it.
- **Fine-tuning changes cross-language geometry only slightly:** band means are at most 0.05, with seed SDs ≤ 0.005.
- **The largest change is at the final hidden state.** There, HI-only and BN-only training move the *other* Indic language away (HI–BN similarity −0.30 and −0.25). This is descriptive only.
- **Pooling:** including the `[EOS]` marker inflates CKA through a length artifact.

**Phase 7 pilot (comparison B, one seed).**
- EN-only training on 66,667 tokens with a schedule matched to that budget gains 0.010 more on EN than the confounded Phase 5 mid-run checkpoint.
- That is roughly half of the multilingual run's apparent advantage. Multilingual still leads by 0.013.
- This needs more seeds.

**Infrastructure and verification:**
- Root-level tests: 131 pass.
- Phase 6 is documented with a run manifest.
- No FLORES contamination was found.
- PaperOrchestra is installed (10/10 skills) and smoke-tested, and the paper workspace passes its validator.
- No dataset, checkpoint or original output was modified.

**Not done, by design or because a decision is needed:**
- the domain-matched control (download and language choice);
- the full Phase 7 runs (seed count and run order);
- the venue, template and TeX;
- a verified bibliography;
- the paper itself.

## 2. Initial Repository State

Recorded before any change: `reports/phase7_preparation/INITIAL_STATE.md`.
- **Git:** HEAD was `b1473b6` with a clean working tree.
- **Phase 5 and Phase 6:** complete.
- **Phase 5 EN seed-42 evaluations:** had scored the 20k-token pilot adapter.
- **Transfer matrix:** printed only, never saved.
- **Representation extractor:** had no adapter option.
- **Root-level pytest:** stopped at collection with 4 import errors.
- **Not present yet:** a Phase 6 README or report, any Phase 7 code, a near-duplicate audit, and a PaperOrchestra installation.
- **Provenance gap:** Phase 4r and Phase 6 run metadata record commit `54802fb`, which does not contain their code.

## 3. Phase 5 Evaluation Corrections

**Evaluator** (`scripts/phase5/evaluate_transfer.py`, commit `ed3c0e3`).
- **Recorded:** the adapter path, the SHA-256 of the adapter and its config, and its `run_metadata.json` (condition, seed, revision and tokens consumed are checked against the request). It also records the evaluation configuration, the environment, the git commit and the elapsed time.
- **Refuses:** to overwrite existing outputs; outputs are written atomically.
- **Alignment:** each sentence is matched to the base model by position, id and text, instead of `zip`.
- **Fails loudly:** on unscorable sentences, missing or duplicate ids, non-finite values, or a count other than 1,012.
- **Unchanged:** `score()` itself is byte-identical to the Phase 5/6 version (source SHA-256 `b741c5e9…` is recorded).

**Re-evaluations (real runs).** Outputs are in `results/phase5/evaluation/corrected_provenance/`; no original file was modified.
- **HI runs:** record commit `ed3c0e3`.
- **EN runs:** started at about 16:54 and 17:19, before `ed3c0e3` existed (17:24), so they record `b1473b6`. The evaluator file they ran was last modified at 16:53:55 and is byte-identical to its version in `ed3c0e3`.

| Run | Adapter scored | Result |
|---|---|---|
| EN s42 final | `results/phase5/en/seed_42/final_200039_tokens` | EN/HI/BN gain 0.1970 / 0.1817 / 0.1282; matches your re-run exactly (max \|ΔNLL\| = 0.0) |
| EN s42 mid-run | `…/checkpoint_66667_tokens` | 0.1582 / 0.1437 / 0.1213; matches your re-run exactly |
| HI s42 final | `results/phase5/hi/seed_42/final_200006_tokens` | identical to the original evaluation, so the neighbouring 100k-budget run was **not** used |
| HI s42 mid-run | `…/checkpoint_66705_tokens` | identical to the original evaluation |

**Before correction**, EN s42 showed gains of 0.085 / 0.100 / 0.088. Those came from the pilot adapter and are now excluded from every statistic.

## 4. Phase 5 Transfer Matrix

`reports/phase5/transfer_matrix.{csv,json}`, built by `scripts/phase5/build_transfer_matrix.py`; analysis in `reports/phase5/transfer_analysis.md`.
- **Status per row:** corrected, valid, duplicate re-run, superseded, or superseded by provenance re-run. No uncertain rows remain.
- **Statistics:** seed-level t intervals and Holm correction; FLORES-document bootstrap per run.

**Final adapters (seed mean ± SD, n = 3; gain in corpus BPB over base):**

| Train ↓ / Eval → | EN | HI | BN |
|---|---|---|---|
| EN-only | 0.1978 ± 0.0011 | 0.1811 ± 0.0013 | 0.1218 ± 0.0057 |
| HI-only | 0.1493 ± 0.0023 | 0.2667 ± 0.0009 | 0.0824 ± 0.0149 |
| BN-only | 0.1490 ± 0.0003 | 0.1560 ± 0.0130 | 0.2260 ± 0.0005 |
| Multi | 0.1795 ± 0.0024 | 0.2550 ± 0.0002 | 0.2161 ± 0.0003 |

**Findings** (descriptive, 3 seeds):
- Every condition improves every language (smallest single-run gain 0.071).
- HI-only and BN-only training improve EN by 75% as much as EN-only training does.
- HI→BN transfer is weaker than EN→BN.
- Between mid-run and final, HI-only training's gain on BN falls in all 3 seeds (−0.031), and BN-only training's gain on HI falls in all 3 seeds (−0.021).
- At equal total budget, Multi is 0.010–0.018 below each specialist.
- The matched-exposure advantage of Multi is confounded by the learning-rate schedule.

## 5. Phase 4 CKA Completion

The Phase 4-repaired base representations and CKA (run by you on 2026-12-07) were **verified and reused, not re-run**:
- **Hashes:** all four representation artifacts match `metadata.json`.
- **Reproduction:** the Phase 7 code reproduces all 111 base CKA values with a maximum difference of 0.0.
- **Permutation null:** all 111 layer × pair units reject it under max-T.

**New finding (this task).**
- One outlier hidden dimension (4) carries up to 41% of the variance of the English sentence vectors at hidden states 17–33.
- 99% of that dimension's variance comes from 5 of the 997 sentences.
- It drives most of the reported "HI–BN (0.65) ≫ EN–HI (0.45)" gap.

**Sensitivity analysis.** I applied a rule fixed on the base model only (variance share > 5%) and excluded the dimensions it flags (0, 4, 21):
- Mean CKA becomes HI–BN 0.67, EN–HI 0.63, EN–BN 0.59.
- The ordering survives, but the gap shrinks from 0.20 to 0.04.

Details: `reports/phase7/cka_analysis.md` §2–3.

## 6. Adapter Representation Extraction

**Implementation.** `scripts/phase4_repaired/extract_representations.py --adapter-dir`, commit `ed3c0e3`.
- **Checks before extraction:** the adapter's config is checked against the base model and the LoRA settings, and its condition, seed and revision against `run_metadata.json`.
- **Loading:** with PEFT in eval mode.
- **Verified load:** every loaded LoRA tensor must equal the safetensors file. Untrained, all-zero adapters are rejected.
- **Recorded:** the provenance, including the SHA-256.
- **Base path unchanged.**
- **Tests:** 11, including that merged-model representations match.

**Runs (real model, MPS):**
- 12 adapters: the final 200k adapter of EN, HI, BN and Multi × seeds 42, 123, 2026, resolved by metadata (`scripts/phase7/extract_adapter_representations.py`).
- 1,131–1,352 s each.
- 13 GB in total, git-ignored.
- Location: `results/phase7/representations/<condition>/seed_<seed>/`.

**Validation of every run:**
- the adapter hash re-computed;
- condition, seed, ≥ 200k tokens and revision match;
- eval mode;
- artifact hashes match;
- 3 arrays of 997 × 37 × 2,560, all finite;
- the sentence list byte-identical to the base;
- the embedding layer exactly unchanged, as expected for LoRA on `q_proj`/`v_proj`.

**Pooling sensitivity:** base model with the `[EOS]` marker included, in `results/phase7/representations_pooling_sensitivity/base_include_marker/`.

**CKA:**
- `results/phase7/cka/analysis_12runs/` with all dimensions;
- `results/phase7/cka/analysis_12runs_excl_dims_0_4_21/` with the outlier dimensions excluded;
- per-run permutation nulls in `results/phase7/cka/within/`: all 12 × 111 units reject;
- `results/phase7/cka/pooling_sensitivity/`.

**Report:** `reports/phase7/cka_analysis.md`.

**Key results (outlier dimensions excluded; seed mean ± SD; n = 3):**

| Model | EN–HI | EN–BN | HI–BN |
|---|---|---|---|
| Base | 0.629 | 0.593 | 0.670 |
| EN-only | 0.631 ± 0.001 | 0.594 ± 0.000 | 0.677 ± 0.001 |
| HI-only | 0.648 ± 0.001 | 0.600 ± 0.001 | 0.676 ± 0.002 |
| BN-only | 0.640 ± 0.001 | 0.615 ± 0.001 | 0.687 ± 0.001 |
| Multi | 0.646 ± 0.001 | 0.608 ± 0.001 | 0.695 ± 0.001 |

The values are mean linear CKA over 37 hidden states.

**Patterns:**
- Cross-language CKA falls slightly in the early layers in 33 of 36 seed-cells, and rises in the middle layers in 36 of 36.
- **At the final hidden state:**
  - HI-only training changes the BN representation (CKA with the base 0.49), and BN-only changes HI (0.46).
  - HI–BN similarity falls by 0.30 and 0.25 respectively.
  - Multi raises it by 0.08.
- **With all dimensions,** English appears heavily reorganised at states 17–23 (CKA with the base 0.07–0.17). That is the outlier-dimension artifact.

All of this is descriptive. H3 and H4, which link geometry to transfer, have not been tested.

## 7. Test Suite Results

`reports/phase7_preparation/TEST_REPORT.md`.

**Default suite** (`venv/bin/python -B -m pytest` from the repository root): **131 passed**, 13 legacy tests deselected.
- New test files: evaluator (17), comparison statistics (8), adapter extraction (11), Phase 7 (22).
- The Phase 6A tests are now importable from the root.

**Legacy suite** (`pytest -m legacy`): 11 passed and 5 known failures.
- The failures are in tests of the *original* `src/analysis` CKA, which lacks input validation.
- The repaired code passes the equivalent checks.
- No assertion was weakened.

**What the tests cover:** they use synthetic data and tiny random models only. Real-data validation is reported separately (§3–6).

**Script interfaces:** `--help` exits cleanly for all 21 research scripts (15 new or changed, 6 original training and evaluation scripts). The original `scripts/phase5/summarize_transfer.py` has no argument parser: it prints the old, *uncorrected* summary and writes nothing. `build_transfer_matrix.py` supersedes it, and it was left unchanged.
- `build_run_manifest.py` previously had no parser; I added one, and the regenerated manifest is identical apart from its timestamp.

## 8. Phase 6 Documentation and Reproducibility

Written from saved artifacts:
- `reports/phase6/PHASE6_RESULTS.md`
- `reports/phase6/PHASE6_LIMITATIONS.md` (14 limitations)
- `scripts/phase6/README.md` (how to reproduce)
- `reports/phase6/PHASE6_RUN_MANIFEST.json`: for each of 6 runs, the config, data and plan hashes, adapter hashes, token counts, timings and software versions.

**Code provenance:**
- Every Phase 6 code file is byte-identical to commit `b1473b6`.
- Each file was last modified before the runs that used it.
- This was established after the fact; the runs themselves recorded `54802fb`.

**Peak memory:** not measured, and recorded as such.

**Result:** PCGrad improved corpus BPB by 0.0003–0.0005 in 9 of 9 seed-language cells (≈0.05%). The mechanism is not established.

## 9. Data Integrity Findings

`reports/data_integrity/near_duplicate_audit.md`.

**Method:** exhaustive comparison (no sampling) with three detectors:
- normalised exact match;
- character 5-gram TF-IDF cosine;
- MinHash with exact Jaccard for every candidate.

**Results:**
- **No FLORES contamination:** no exact or high-similarity match between training or validation data and FLORES devtest or dev. The 6 borderline pairs inspected share only topic words.
- **Train vs validation:** 105 high-similarity *templated* pairs, mostly EN. They make validation NLL slightly optimistic, but no FLORES result depends on it.
- **Not covered:** translation-level overlap, which needs an embedding search (item 16).

**Integrity of existing data and outputs:**
- All 18 raw-data checksums (`data/manifests/checksums.sha256`) and all 9 processed Phase 5 checksums (`data/processed/phase5/SHA256SUMS`) verify.
- No file under `data/raw`, `data/processed/phase5`, `results/phase3`–`phase6` (except the new `corrected_provenance/` directory) or `reports/audits/` was modified after the task started.

## 10. Git Commit and Provenance

| Commit | Content |
|---|---|
| `ed3c0e3` (17:24) | Evaluator provenance; adapter extraction; root tests; Phase 7 infrastructure; audit and manifest scripts. The HI re-evaluations, all adapter extractions and every later run record this or a later commit, which contains their code. The two EN re-evaluations started minutes earlier and record `b1473b6`; their evaluator file is byte-identical to the one committed here (§3). |
| `3ef9692` | Transfer matrix and analysis; corrected evaluation summaries; Phase 6 reports; data audit; PaperOrchestra reports; paper workspace; seed-42 representation metadata and within-run CKA; outlier-dimension rule and `--exclude-dims` (default output verified byte-identical) |
| final commit (adds this report; `git log -1 -- reports/phase7_preparation/FINAL_COMPLETION_REPORT.md`) | see the list below |

**Content of the final commit:**
- **Analyses:**
  - 12-run CKA, with and without the outlier dimensions;
  - pooling-sensitivity CKA;
  - within-run nulls for seeds 123 and 2026;
  - metadata for all 12 representation runs.
- **Pilot:** comparison-B training metadata, logs and evaluation summary, plus `scripts/phase7/compare_schedule_matched.py` with its test and output. The script ran from the working tree just before this commit; the committed file is the one that ran.
- **Reports:** `reports/phase7/cka_analysis.md`, `paper_workspace/inputs/experimental_log.md`, and this report.
- **Updates:** the design, transfer analysis, research brief and test report.
- **Manifests.**

**How the commits were made:**
- Files were added by explicit path, and `git diff --cached --stat` was inspected each time.
- No amend and no push.
- The staged changes contain no credentials or email addresses.
- **Note before publishing:** run metadata, here and in earlier commits, contains absolute local paths that include your macOS username.

**Large artifacts** are git-ignored and listed with size and SHA-256 in `reports/phase7_preparation/ARTIFACT_MANIFEST.tsv` (374 files, 17.1 GB: adapters, representation arrays, per-sentence outputs). Tracked outputs are listed in `reports/phase7_preparation/OUTPUT_MANIFEST.sha256` (367 files), verifiable with `shasum -a 256 -c`.

## 11. PaperOrchestra Installation

`reports/paperorchestra/INSTALLATION_REPORT.md`.
- **Source:** commit `8fa11ba` cloned to `~/paper-orchestra`, with its own venv (`~/paper-orchestra/.venv`).
- **Skills:** all 10 skills that ship a `SKILL.md` are symlinked into `~/.claude/skills/`.
- **`setup.sh` was read but not run.** It would create `.env` with API-key prompts and link skills for other agents. Only its Claude Code linking step was reproduced.
- No API keys were created.
- **Caution:** `agent-research-aggregator` can read agent caches that may hold private data.

## 12. PaperOrchestra Smoke Test

**Where:** run in the session scratch directory with PaperOrchestra's own minimal example. Its "results" are synthetic test data written by the PaperOrchestra authors.

**Results:**
- Bundled unit tests: 163/163 pass.
- `init_workspace`, `validate_inputs`, `extract_metrics`, `latex_sanity`, `anti_leakage_check` and `levenshtein_match`: all OK.
- `check_tex_packages`: **exit 1**, because no `pdflatex` is installed.

The full pipeline was not run. Log: `reports/paperorchestra/smoke_test_log.txt`.

## 13. Paper Workspace Preparation

| File | Content |
|---|---|
| `paper_workspace/inputs/idea.md` | research brief: problem, hypotheses labelled UNTESTED, method, evidence, limitations |
| `paper_workspace/inputs/experimental_log.md` | generated from artifacts by `scripts/paper/build_experimental_log.py`, with a source path under every table |
| `paper_workspace/inputs/conference_guidelines.md` | **placeholder**: no venue chosen |
| `paper_workspace/inputs/template.tex` | PaperOrchestra's generic template, to be replaced by the venue's template |
| `paper_workspace/inputs/refs.bib` | **empty on purpose**: no reference has been verified |

**Validation:** `validate_inputs.py --workspace paper_workspace/` → "OK: all 4 required inputs present and well-formed" (exit 0). The experimental log has 11 source-cited sections, no MISSING entries, and no figure or table numbers or citations.

## 14. Phase 7 Research Design

See `reports/phase7/PHASE7_DESIGN.md` and `configs/phase7/experiment_design.yaml`.

**Objective:** separate shared adaptation (format, domain, optimisation) from language-specific transfer, and test whether representation geometry is associated with the language-specific part.

**Hypotheses H1–H5:** all untested.

**Conditions:**
- A: equal total budget.
- B: equal per-language exposure with a schedule matched to each run's budget (66,667 tokens, 33 updates). This replaces the confounded mid-run comparison.
- Word-shuffled diagnostic control: ready.
- Domain-matched unrelated-language control: blocked.

**Decomposition:** `T^specific_{A→B} = T_{A→B} − T_{control→B}`, paired by seed. It is operational, not causal.

**Statistics:**
- The seed is the unit of inference (5 seeds planned for the central cells).
- t intervals, d_z and Holm correction.
- Document bootstrap as a secondary measure.
- Sensitivity checks: per-sentence BPB, EOS-marker pooling, outlier-dimension exclusion, leave-one-seed-out.

**Cost:** about 3–4 days of sequential compute on the M4.

**Pilot:** one lightweight run of comparison B, EN-only, seed 42, 66,667 tokens (§4a of the design).
- **Training:** 2,003 s, with the learning rate decayed as planned. **Evaluation:** 1,241 s.
- **Gain over base:** EN 0.1685, HI 0.1506, BN 0.1423.
- **Against the Phase 5 mid-run checkpoint** (same seed, same token count, schedule for 200k): +0.010 on EN.
- **Against Multi** (seed 42): Multi is still ahead by 0.013 on EN, and all three Multi seeds lie above the pilot.
- **Reading:** about half of Multi's apparent matched-exposure advantage was the learning-rate schedule.
- **Unexpected:** BN transfer is higher (0.142) than in any EN-only checkpoint of the 200k runs (0.117–0.128).
- **Caveat:** this is one seed. Seeds 123 and 2026 are needed before drawing any conclusion.
- **Infrastructure:** the run also exercised `run_phase7_training.py --execute --evaluate` end to end on real data.

## 15. Remaining Blockers

| Blocker | Blocks Phase 7? | What is needed |
|---|---|---|
| Domain-matched control data | Blocks H1/H2 with the stronger control only. The word-shuffled control and comparison B can run without it. | Your approval to download about 10k Samanantar pairs of one more language, and the choice of language: Tamil recommended (unrelated script and family), Marathi as a related-script contrast |
| Seed count (3 vs 5) | Blocks the full schedule, not its first runs | Your decision; 5 seeds add about 2 days of compute |
| Run order | No | Recommended: B → word-shuffled controls → extra seeds |
| Venue, guidelines and template | Blocks the writing session only | Your choice of venue |
| TeX distribution | Blocks PDF compilation only | Install MacTeX or BasicTeX |
| Verified references | Blocks the writing session only | A literature review with verified entries |
| Cross-lingual contamination check | No | Optional embedding-based search |

## 16. Exact Next Steps

1. **Review** this report, `reports/phase5/transfer_analysis.md`, `reports/phase7/cka_analysis.md` and `reports/phase7/PHASE7_DESIGN.md`.
2. **Decide** the domain-matched control (approve a download and choose the language), the seed count (3 or 5) and the run order.
3. **Finish comparison B for EN-only** (≈1 h each including evaluation):
   ```bash
   export HF_HUB_OFFLINE=1
   venv/bin/python -B scripts/phase7/run_phase7_training.py --comparison B --condition en --seed 123 --execute --evaluate
   venv/bin/python -B scripts/phase7/run_phase7_training.py --comparison B --condition en --seed 2026 --execute --evaluate
   ```
   Then run `venv/bin/python -B scripts/phase7/compare_schedule_matched.py`, which writes `comparison_3runs.json`.
4. **Run comparison B for HI and BN** (seeds 42, 123, 2026), then the word-shuffled controls: `--comparison control --condition shuffled_{en,hi,bn}`. Each control is 200k tokens, ≈1.6 h plus evaluation.
5. **After you approve the download,** build the domain-matched control and run it with the same seeds.
6. **Compute the control-adjusted transfer.** Run `scripts/phase7/transfer_decomposition.py` with a registry of the evaluated runs, then relate it to the CKA statistics, reporting both CKA versions (H3/H4, exploratory).
7. **Before any writing session:**
   - choose a venue and replace `conference_guidelines.md` and `template.tex`;
   - install a TeX distribution;
   - do a literature review with verified `refs.bib` entries;
   - regenerate the log with `venv/bin/python -B scripts/paper/build_experimental_log.py --replace`.
8. **Before publishing to GitHub:** decide whether the absolute local paths in run metadata are acceptable. Then push. Nothing has been pushed.
