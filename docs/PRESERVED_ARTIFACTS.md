# Preserved Artifacts

Research artifacts kept in the repository, what they are for, and whether git tracks them. Sizes are on-disk sizes on 2026-12-13. Every git-ignored file listed here is hashed in `reports/final_research_dossier/ARTIFACT_MANIFEST.tsv`; tracked outputs are hashed in `reports/final_research_dossier/OUTPUT_MANIFEST.sha256`.

## Data

| Artifact | Location | Size | In git | Purpose |
|---|---|---:|---|---|
| Raw FLORES-200, Samanantar samples, IndicGenBench | `data/raw/` | 28 MB | no (checksums in `data/manifests/checksums.sha256`) | Source data; re-downloadable, deterministic |
| Phase 2 Samanantar splits | `data/processed/translation/` | 12 MB | no | Input to `prepare_phase5.py` |
| Phase 5 splits and FLORES devtest | `data/processed/phase5/` | 14 MB | `SHA256SUMS`, `preparation_report.json` | Training and evaluation data of Phases 5–7 |
| Token-shuffled control | `data/processed/phase7/token_shuffled/` | | `MANIFEST.json` | Experiment C training data |
| Word-shuffled control | `data/processed/phase7/word_shuffled/` | | `MANIFEST.json` | Superseded, unused by any result; kept with its manifest |

## Results

| Artifact | Location | Size | In git | Purpose |
|---|---|---:|---|---|
| Phase 3 baselines | `results/phase3/` | 0.7 MB | metrics and logs; predictions ignored | Zero-shot baselines (partly invalid; not used) |
| Original Phase 4 outputs | `results/phase4/` | 287 MB | metadata, CKA, plots | Record of the original (invalid) gradient analysis and correct CKA |
| Phase 4r base representations and CKA | `results/phase4_repaired/` | 1.1 GB | CKA tables, metadata | Base-model geometry used by every CKA comparison |
| Phase 5 adapters, logs, evaluations | `results/phase5/` | 587 MB | metadata, logs, summaries | 12 runs (4 conditions × 3 seeds); Phase 5 multilingual adapters are the B reference for seeds 42/123/2026 |
| Phase 6 gradients and PCGrad runs | `results/phase6/` | 281 MB | metadata, logs, metrics | 6A gradients (validated in Experiment E), 6B/6C runs |
| Phase 7 runs A, B, C | `results/phase7/{schedule_matched,multilingual_reference,shuffled_control}/` | 488 MB | metadata, manifests, per-update logs | 22 final-programme adapters |
| Phase 7 evaluations | `results/phase7/evaluation/` | 42 MB | summaries; per-sentence files ignored | FLORES-devtest scores of base, A, B, C |
| Phase 7 representations | `results/phase7/representations/` | 36 GB | `metadata.json` only | 34 adapter runs × 3 languages × 997 × 37 × 2,560 |
| Pooling sensitivity | `results/phase7/representations_pooling_sensitivity/` | 1.1 GB | metadata | Base model with the `[EOS]` marker included |
| CKA analyses | `results/phase7/cka/` | 39 MB | yes | 12-run and 34-run analyses, within-run nulls, outlier dimensions |
| Statistics | `results/phase7/statistics/` | 0.3 MB | yes | E1–E6, CKA–transfer relation, sensitivity, gradient validation |
| Integrity records | `results/phase7/integrity/` | | yes | Trainer smoke tests, control audit, independent verification |
| Queue log and schedule targets | `results/phase7/manifests/` | 0.6 MB | `queue_log.jsonl`, `schedule_targets.json`; job logs ignored (`*.log`) | Execution record of all 70 jobs |
| Comparison-B pilot | `results/phase7/training/`, `results/phase7/evaluation/B/` | 44 MB | metadata, summary | One-seed pilot of 2026-12-07; not part of Experiment A |

## Backups and smoke tests (git-ignored, kept)

| Artifact | Location | Size | Why kept |
|---|---|---:|---|
| Phase 5 results snapshot (2026-12-01) | `backups/phase5_results_backup_20261201_2325.tar.gz` | 311 MB | Taken before the Phase 5 evaluation repair; original state of the outputs |
| Original Phase 4 representations (2026-11-30) | `results/phase4/backups/representations_20261130T141430Z/` | 139 MB | Representations from before the fp16 CKA fix (audit §9.3) |
| Phase 6 smoke-test run | `results/phase6/pcgrad/smoke/` | 45 MB | Smoke test of the PCGrad trainer; its interrupted duplicate staging copy was removed (byte-identical adapter) |

## Provenance records

| Record | Location |
|---|---|
| Predeclared final-programme plan | `reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md` (commit `0b43c52`) |
| Phase 5 transfer matrix with row status | `reports/phase5/transfer_matrix.json` |
| Phase 6 run manifest | `reports/phase6/PHASE6_RUN_MANIFEST.json` |
| Environments | `requirements-lock.txt` (Phases 5–7), `reports/phase3/environment-lock.txt`, `reports/phase4/environment-lock.txt` |
| Output and artifact hashes | `reports/final_research_dossier/{OUTPUT_MANIFEST.sha256,ARTIFACT_MANIFEST.tsv}`; the 2026-12-07 manifests in `reports/phase7_preparation/` record the state at that date |

## Not preserved

- Model base weights: in the local Hugging Face cache, never copied into the repository.
- Tokenizer copies inside adapter directories: git-ignored; identical to the base tokenizer (hash checked by every evaluation).
