# Scripts

Every runnable script takes `--help` (library modules such as `*_lib.py`, `*_common.py`, `p7_plan.py`, `p7_stats.py` and `phase6/pcgrad.py` are imported, not run). The Phase 4r, 6 and 7 scripts refuse to overwrite existing outputs; the Phase 5 trainer does not, so give it a new output location. Run from the repository root with `venv/bin/python -B <script>`.

Status: **active** = part of the reproduction path in `docs/REPRODUCIBILITY.md`; **record** = produced a preserved artifact and is kept for provenance, but superseded.

## `data/` — Phases 1–2

| Script | Purpose | Status |
|---|---|---|
| `download_flores.py`, `download_samanantar.py`, `download_indicgenbench.py` | Download raw data to `data/raw/` (refuse to overwrite without `--overwrite`) | active |
| `prepare_samanantar.py` | Clean, deduplicate and split Samanantar into `data/processed/translation/samanantar/` | active |
| `check_leakage.py`, `check_flores_leakage.py`, `validate_phase2.py` | Phase 2 exact-overlap and data audits → `reports/data_quality/` | active |
| `near_duplicate_audit.py` | Near-duplicate audit of the Phase 5 data → `reports/data_integrity/` | active |

## `phase4_repaired/` — gradients and base-model CKA (see its README)

`extract_representations.py` (also used with `--adapter-dir` for every adapter in Phase 7), `compute_cka.py`, `cka_lib.py`, `extract_gradients.py`, `gradients_lib.py`, `analyze_gradients.py`, `aggregate_seeds.py`, `p4r_common.py` — active.

## `phase5/` — fine-tuning and transfer matrix

| Script | Purpose |
|---|---|
| `prepare_phase5.py` | Build `data/processed/phase5/` (train/validation splits, FLORES devtest) |
| `train_lora.py` | Token-budget LoRA trainer (the recipe every later phase reuses) |
| `evaluate_transfer.py` | FLORES-devtest NLL and bits per byte; `--extended` adds the first-token diagnostic and adapter-load verification |
| `build_transfer_matrix.py` | `reports/phase5/transfer_matrix.{csv,json}` |

## `phase6/` — gradient conflict and PCGrad (see its README)

`measure_gradients.py`, `gradient_conflict_lib.py`, `train_pcgrad.py`, `pcgrad.py`, `evaluate_pcgrad.py`, `build_run_manifest.py` — active.

## `phase7/` — adapter geometry and the final programme

| Script | Purpose | Status |
|---|---|---|
| `p7_common.py`, `p7_stats.py`, `p7_plan.py` | Shared helpers: adapter resolution, statistics, model-free schedule replay | active |
| `extract_adapter_representations.py` | Representations of the 12 Phase 5 adapters | active |
| `outlier_dimensions.py` | Base-model outlier-dimension rule (dimensions 0, 4, 21) | active |
| `compute_phase7_cka.py` | CKA across base and adapters, bootstrap, permutation nulls | active |
| `schedule_targets.py` | Predeclared update counts and learning-rate schedules | active |
| `build_token_shuffled.py` | Token-shuffled control data (Experiment C) | active |
| `train_phase7.py` | Phase 5 recipe plus schedule matching and token-id input | active |
| `check_trainer_equivalence.py` | Real-model smoke tests of `train_phase7.py` (≈10 min) | active |
| `run_final_programme.py` | Resumable, verifying queue for Experiments A–D | active |
| `final_statistics.py` | Estimands E1–E6, tests, bootstrap, robustness | active |
| `cka_transfer_relation.py`, `cka_sensitivity.py` | CKA–transfer relation; subsample sensitivity | active |
| `validate_gradients.py` | Experiment E: Phase 6A gradient validation | active |
| `independent_verification.py` | Recomputes headline numbers without sharing analysis code | active |
| `audit_token_shuffled_control.py` | Post hoc character-integrity audit of the control data | active |
| `plot_e2_paired.py` | E2 per-seed figure | active |
| `run_phase7_training.py`, `compare_schedule_matched.py` | Comparison-B pilot (2026-12-07) | record |
| `build_control_data.py` | Word-shuffled control data, superseded by the token-shuffled control | record |

## Other

- `make_artifact_manifest.py` — SHA-256 manifests of tracked outputs and git-ignored artifacts.
- `paper/build_experimental_log.py` — builds `paper_workspace/inputs/experimental_log.md` from Phase 5–7-preparation artifacts (does not include the final programme).

The original Phase 1–4 package in `src/` is legacy code; see `src/README.md`.
