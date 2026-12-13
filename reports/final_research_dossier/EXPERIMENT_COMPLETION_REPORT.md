# BhashaProbe: Experiment Completion Report (Final Programme, Experiments A–E)

*Final research dossier, document 2 of 6. Execution record of the predeclared final programme (`reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md`, committed in `0b43c52` before any run). Results are in `FINAL_RESULTS.md`; their interpretation and limits are in `SCIENTIFIC_VALIDITY_AND_LIMITATIONS.md`.*

## 1. Summary

| Item | Value |
|---|---|
| Jobs in the queue | 70 (`scripts/phase7/run_final_programme.py`) |
| Completed and verified | **70 / 70**; 0 failed, 0 retried, 0 skipped, 0 excluded |
| Queue run | 2026-12-11 08:09 UTC → 2026-12-13 02:08 UTC (42.0 job-hours on one Apple M4, 16 GB) |
| Log | `results/phase7/manifests/queue_log.jsonl` (one start and one verified finish per job), per-job logs in `results/phase7/manifests/job_logs/`, driver output in `results/phase7/manifests/driver_stdout.log` |
| Code commits recorded by the runs | `7ee9941` (all of Experiment A, the base and Phase 5 re-evaluations) and `514ae0b` (B seeds 7/3407, C, all representations). Both commits contain identical training, evaluation and extraction code; `514ae0b` changed only the analysis script `final_statistics.py` (§5, item 3). Every training run records `code_uncommitted: false`. |
| Pre-run checks | Real-model smoke tests (`results/phase7/integrity/trainer_smoke_tests.json`): the Phase 7 trainer is bit-identical to the Phase 5 trainer (max difference 0.0 over 144 tensors); the threshold rule gives the planned updates and learning rates; token-id input works; LoRA initialisation is identical across conditions and equals the Phase 6 seed-42 initial hash. Extended evaluator reproduces Phase 5 NLLs exactly. |

## 2. Runs by experiment

### Experiment A: schedule-matched monolingual (15 / 15)

Directory `results/phase7/schedule_matched/p7A_{lang}_s{seed}/`; evaluations `results/phase7/evaluation/schedule_matched/`.

| Seed | Updates (target) | EN tokens | HI tokens | BN tokens |
|---|---:|---:|---:|---:|
| 42 | 95 (95) | 66,667 | 66,699 | 66,764 |
| 123 | 96 (96) | 66,670 | 66,719 | 66,825 |
| 2026 | 96 (96) | 66,668 | 66,690 | 66,679 |
| 7 | 96 (96) | 66,672 | 66,762 | 66,741 |
| 3407 | 96 (96) | 66,670 | 66,716 | 66,852 |

- The learning rate at every update equals that of the multilingual run of the same seed (checked from the `train_log.jsonl` files for all 15 runs against B and C).
- Training time 1,112–6,200 s per run (median 1,762 s); the spread is due to memory swapping on the 16 GB machine, not to the configuration.

### Experiment B: multilingual reference (5 / 5)

| Seed | Source | Updates | Tokens EN / HI / BN | Evaluation |
|---|---|---:|---|---|
| 42 | Phase 5 adapter `results/phase5/multi/seed_42/final_200093_tokens` | 95 | Phase 5 metadata; replay-verified | re-evaluated, `results/phase7/evaluation/multilingual_reference/p5_multi_s42_*` |
| 123 | Phase 5 adapter | 96 | replay-verified | re-evaluated |
| 2026 | Phase 5 adapter | 96 | replay-verified | re-evaluated |
| 7 | new, `results/phase7/multilingual_reference/p7B_multi_s7/` | 96 | 66,620 / 66,762 / 66,618 (200,000) | new |
| 3407 | new, `…/p7B_multi_s3407/` | 96 | 66,635 / 66,716 / 66,852 (200,203) | new |

- The re-evaluations of the Phase 5 adapters reproduce the original Phase 5 per-sentence NLLs exactly (max |ΔNLL| = 0.0 for all 3 seeds × 3 languages), and the base re-evaluation reproduces the Phase 5 base exactly.
- For seeds 7 and 3407 the per-language token counts of the multilingual run equal the A runs of the same seed wherever the multilingual stream reached the 66,667 threshold in that language (e.g. HI 66,762 / BN 66,852), confirming the shared data order.
- Training time 4,641 s (seed 3407) and 19,335 s (seed 7, slowed by memory swapping).

### Experiment C: token-shuffled control (5 / 5)

Directory `results/phase7/shuffled_control/p7C_shufmulti_s{seed}/`; data `data/processed/phase7/token_shuffled/` (`MANIFEST.json`, shuffle seed 20261211).

- Updates 95/96/96/96/96; total tokens 200,093 / 200,138 / 200,007 / 200,000 / 200,203. Per-update token counts and learning rates are **identical** to B of the same seed (checked for all 5 seeds; for seeds 42/123/2026 against the Phase 5 token totals).
- Training time 5,161–13,091 s.

### Experiment D: representations (22 / 22)

`results/phase7/representations/{A_en,A_hi,A_bn}/seed_*/` (15), `multi/seed_{7,3407}/` (2), `C_shufmulti/seed_*/` (5); 1,096–1,130 s each. Each: 3 arrays of 997 × 37 × 2,560, finite; verified adapter load; sentence list identical to the base. With the 12 Phase 5 adapters this gives 34 adapter runs for CKA (`results/phase7/cka/final_all_dims/`, `results/phase7/cka/final_excl_dims_0_4_21/`).

### Experiment E: gradients (validation, no new run)

`results/phase7/statistics/gradient_validation.json`: 48 / 48 checks on the stored Phase 6A gradients pass (parameter order, finiteness, non-zero LoRA-A and LoRA-B gradients, objective, token budgets, subset disjointness, model and adapter state). Per the predeclared rule, the repaired Phase 4 extractor was therefore **not** re-run.

## 3. Verification applied to every job

- **Training:** manifest complete; saved adapter reloaded and equal to the live parameters, finite, LoRA-B non-zero; update count = target; token budget met with no recycling; per-update log complete.
- **Evaluation:** 3 × 1,012 sentences scored in order with ids and text matched to the base; adapter hash = training manifest hash; every LoRA tensor verified as loaded; tokenizer identical to the base (SHA `41e00ecc…`).
- **Representations:** artifact hashes, shapes, finiteness, sentence list, adapter hash.
- **After the queue (independent):** `scripts/phase7/independent_verification.py` → `results/phase7/integrity/independent_verification.json`. It shares no code with the analysis, recomputes every corpus BPB and the E2/E4 estimates from the per-sentence files, and re-hashes all 22 adapter files against their evaluation and representation records. Result: all agree (to < 1e-5) and 22 / 22 hashes match. `final_statistics.py` also re-checks all 75 corpus BPB values against the evaluation summaries (0 mismatches).

## 4. Analyses executed

| Analysis | Script | Output |
|---|---|---|
| E1–E6, article bootstrap, robustness | `scripts/phase7/final_statistics.py` | `results/phase7/statistics/final/` |
| CKA, all dimensions, with within-run permutation nulls | `scripts/phase7/compute_phase7_cka.py --within` | `results/phase7/cka/final_all_dims/`, `results/phase7/cka/within/` |
| CKA, outlier dimensions 0/4/21 excluded | `compute_phase7_cka.py --exclude-dims 0,4,21` | `results/phase7/cka/final_excl_dims_0_4_21/` |
| CKA–transfer relation (6 directed pairs) | `scripts/phase7/cka_transfer_relation.py` | `results/phase7/statistics/cka_transfer_relation.json` |
| CKA document-subsample sensitivity | `scripts/phase7/cka_sensitivity.py` | `results/phase7/statistics/cka_sensitivity.json` |
| Gradient validation and consolidation | `scripts/phase7/validate_gradients.py` | `results/phase7/statistics/gradient_validation.json` |
| Control data audit (descriptive, post hoc) | `scripts/phase7/audit_token_shuffled_control.py` | `results/phase7/integrity/token_shuffled_control_audit.json` |

## 5. Deviations, incidents and decisions

1. **Comparison-B pilot (2026-12-07) is not part of Experiment A.** It used a 33-update schedule matched to its own budget, not the multilingual run's schedule. It is reported only as a pilot.
2. **Word-shuffled control data (2026-12-07) superseded** by the token-shuffled control specified in the directive. It was not used for any result.
3. **`final_statistics.py` fix (`514ae0b`, during the queue).** A trial run on partial data crashed for conditions with fewer than two seeds. The fix affects only `--allow-missing` mode; with complete data the code path is unchanged. Runs started after the commit record `514ae0b`; the trainer, evaluator and extractor are byte-identical between `7ee9941` and `514ae0b`.
4. **Control audit written after the results (descriptive).** The control's results were unexpectedly strongly negative for HI and BN. A data-only audit was added to document why (`FINAL_RESULTS.md` §4). **The control was not changed, replaced or re-run**, as the directive requires; the audit is labelled post hoc in its own output.
5. **Independent verification script** added after the queue (no effect on results).
6. **Experiment E** — Phase 4-repaired gradient extraction not re-run (§2, predeclared rule).
7. **Watcher false alarms (operational only).** The first watcher's 3-hour stall limit fired during the 5.4-hour B seed-7 training run; a second watcher fired immediately because macOS `find` rejected its date syntax. Neither affected any job; the queue itself never stopped.
8. **Slow runs.** The 16 GB machine swapped heavily (≈9.6 GB of swap in use) while other applications were open, stretching some runs by 3–10×. Durations are recorded per run; no run was interrupted, retried or altered.
9. **Not executed (out of scope or blocked):** Phase 3 XorQA/XQuAD repairs (out of scope); the domain-matched unrelated-language control (needs a download, declined for now); any new language, model, objective, dataset or sweep (scope lock).

## 6. Completion gates

| Gate | Requirement | Status |
|---|---|---|
| 1 | All Experiment A–C runs trained, verified (checkpoint, logs, budget, metadata) and evaluated on full FLORES devtest | Met: 22 new training runs + 3 validated Phase 5 runs; 26 evaluations |
| 2 | Representations and CKA for base, A, B, C | Met: 22 new extractions; CKA over 34 adapter runs, see `FINAL_RESULTS.md` §6 |
| 3 | Statistics as predeclared, with robustness | Met: `results/phase7/statistics/final/`, independently verified |
| 4 | Reproducibility: tests, metadata, commits containing the code, reproduction guide | Met: see `REPRODUCIBILITY_GUIDE.md`; final commit list in the final execution report |
| 5 | Dossier documents with honest hypothesis assessment, no manuscript | Met: documents 1–6 of this dossier |
