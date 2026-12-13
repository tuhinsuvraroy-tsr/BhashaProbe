# Reproducibility

Commands that produced the results of the final programme (Phase 7), in order; §8 points to the earlier phases. Every script refuses to overwrite existing outputs: re-running writes nothing new unless the target directory is absent.

## 1. Environment

| Item | Value |
|---|---|
| Hardware used | Apple M4, 16 GB unified memory, PyTorch MPS backend |
| Python | 3.14.6 (virtual environment `venv/`) |
| Key packages | torch 2.15.0, transformers 5.23.0, peft 0.22.0, safetensors 0.8.0, tokenizers 0.23.3, numpy 2.5.5, scipy 1.18.1 (full list: `requirements-lock.txt`) |
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`, from the local Hugging Face cache (offline) |
| Numerics | Model in fp16 on MPS; LoRA parameters fp32; CKA in float64; pooling in float32 |

```bash
python3.14 -m venv venv
venv/bin/pip install -r requirements-lock.txt
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```

The model must already be in the Hugging Face cache at that revision. No script downloads it, because every load is offline.

## 2. Data

| Data | Location | Integrity |
|---|---|---|
| Raw FLORES-200, Samanantar samples | `data/raw/` | `shasum -a 256 -c data/manifests/checksums.sha256` |
| Phase 5 training, validation and evaluation splits | `data/processed/phase5/` | `shasum -a 256 -c data/processed/phase5/SHA256SUMS` |
| Token-shuffled control | `data/processed/phase7/token_shuffled/` | hashes in its `MANIFEST.json` |

The raw data and the Phase 5 splits are rebuilt with the commands below. The download scripts refuse to overwrite existing data unless given `--overwrite`; the downloads are deterministic and reproduce the checksummed files.

```bash
venv/bin/python -B scripts/data/download_flores.py
venv/bin/python -B scripts/data/download_samanantar.py      # 10,000 pairs per language, seed 42
venv/bin/python -B scripts/data/prepare_samanantar.py       # data/processed/translation/samanantar/
venv/bin/python -B scripts/phase5/prepare_phase5.py         # data/processed/phase5/
```

The token-shuffled control is rebuilt deterministically with:

```bash
venv/bin/python -B scripts/phase7/build_token_shuffled.py      # shuffle seed 20261211
```

## 3. Checks before training

```bash
venv/bin/python -B -m pytest -v                                    # unit tests (synthetic data, tiny models)
venv/bin/python -B scripts/phase7/schedule_targets.py              # replay of the Phase 5 sampler; predeclared update counts
venv/bin/python -B scripts/phase7/check_trainer_equivalence.py     # real model: Phase 7 trainer bit-identical to Phase 5 (~10 min)
venv/bin/python -B scripts/phase7/validate_gradients.py            # Experiment E: Phase 6A gradient validation
```

## 4. Training, evaluation and representations (Experiments A–D)

```bash
venv/bin/python -B scripts/phase7/run_final_programme.py --list    # status of all 70 jobs
venv/bin/python -B scripts/phase7/run_final_programme.py           # run / resume (sequential; 42 job-hours on the M4 with memory swapping)
```

The driver runs each job in a fixed order. The exact command of every job is recorded in `results/phase7/manifests/queue_log.jsonl`, and its output in `results/phase7/manifests/job_logs/`.

| Block | Job | Command |
|---|---|---|
| E0 | Base model, extended evaluation | `scripts/phase5/evaluate_transfer.py --extended --condition base --run-label base --output-dir results/phase7/evaluation/base_extended` |
| A | Schedule-matched monolingual run | `scripts/phase7/train_phase7.py --experiment A_schedule_matched_monolingual --run-id p7A_<lang>_s<seed> --condition <lang> --languages <lang> --seed <seed> --token-budget 66667 --update-rule thresholds --num-updates <N_s> --expected-updates <N_s> --run-dir results/phase7/schedule_matched/p7A_<lang>_s<seed>` |
| B | Multilingual reference (seeds 7, 3407) | `train_phase7.py ... --condition multi --languages en,hi,bn --token-budget 200000 --update-rule phase5 --expected-updates <N_s>` |
| C | Token-shuffled control | `train_phase7.py ... --condition shuffled_multi --languages en,hi,bn --token-budget 200000 --update-rule phase5 --data-kind token_ids --data-dir data/processed/phase7/token_shuffled` |
| eval | Every adapter | `evaluate_transfer.py --extended --condition <c> --seed <s> --adapter-dir <adapter> --base-results-dir results/phase7/evaluation/base_extended --run-label <run_id> --output-dir results/phase7/evaluation/<group>` |
| D | Representations | `scripts/phase4_repaired/extract_representations.py --adapter-dir <adapter> --condition <c> --seed <s> --name <group>/seed_<s> --output-root results/phase7/representations` |

`N_s` is the predeclared update count of seed s in `results/phase7/manifests/schedule_targets.json`: 95 for seed 42 and 96 for every other seed.

## 5. Analysis

```bash
venv/bin/python -B scripts/phase7/final_statistics.py                    # transfer matrices, tests, robustness
venv/bin/python -B scripts/phase7/outlier_dimensions.py                  # only if absent (base-model outlier rule)
venv/bin/python -B scripts/phase7/compute_phase7_cka.py --within --output-dir results/phase7/cka/final_all_dims
venv/bin/python -B scripts/phase7/compute_phase7_cka.py --exclude-dims 0,4,21 --output-dir results/phase7/cka/final_excl_dims_0_4_21
venv/bin/python -B scripts/phase7/cka_transfer_relation.py \
    --analysis-all results/phase7/cka/final_all_dims --analysis-excl results/phase7/cka/final_excl_dims_0_4_21
venv/bin/python -B scripts/phase7/cka_sensitivity.py
venv/bin/python -B scripts/phase7/plot_e2_paired.py                      # E2 per-seed figure
venv/bin/python -B scripts/phase7/audit_token_shuffled_control.py        # post-hoc control data audit (descriptive)
venv/bin/python -B scripts/phase7/independent_verification.py            # recomputation sharing no code with the analysis
venv/bin/python -B scripts/make_artifact_manifest.py --out <new path> --outputs-out <new path>
```

## 6. Integrity verification

```bash
shasum -a 256 -c reports/final_research_dossier/OUTPUT_MANIFEST.sha256          # tracked outputs
# git-ignored artifacts (adapters, arrays, per-sentence outputs): compare with ARTIFACT_MANIFEST.tsv
venv/bin/python -B scripts/phase7/run_final_programme.py --list                  # every job: DONE + "ok"
```

## 7. Expected outputs

| Path | Content |
|---|---|
| `results/phase7/schedule_matched/p7A_<lang>_s<seed>/` | adapter, `run_manifest.json`, `train_log.jsonl` (learning rate, tokens, loss and gradient norm of every update), `validation_log.jsonl` |
| `results/phase7/multilingual_reference/p7B_multi_s{7,3407}/` | the same, for the two new multilingual references |
| `results/phase7/shuffled_control/p7C_shufmulti_s<seed>/` | the same, for the token-shuffled controls |
| `results/phase7/evaluation/<group>/<label>_{summary.json,<lang>_per_example.jsonl}` | evaluations (1,012 sentences × 3 languages) |
| `results/phase7/representations/<group>/seed_<seed>/` | 997 × 37 × 2,560 sentence representations per language |
| `results/phase7/statistics/` | final statistics, gradient validation, CKA–transfer relation, CKA sensitivity |
| `results/phase7/integrity/trainer_smoke_tests.json` | real-model trainer equivalence report |
| `results/phase7/integrity/token_shuffled_control_audit.json` | character-integrity audit of the control data (post hoc) |
| `results/phase7/integrity/independent_verification.json` | independent recomputation and adapter-hash cross-check |
| `results/phase7/cka/final_all_dims/`, `final_excl_dims_0_4_21/` | CKA over the base and 34 adapter runs |

## 8. Earlier phases

| Phase | Commands | Outputs |
|---|---|---|
| 4r | `scripts/phase4_repaired/README.md` (representations, CKA, gradients) | `results/phase4_repaired/` |
| 5 | `scripts/phase5/train_lora.py --condition {en,hi,bn,multi} --token-budget 200000 --seed {42,123,2026} --output-dir <new dir>`; then `scripts/phase5/evaluate_transfer.py --condition <c> --seed <s> --adapter-dir <adapter> --output-dir <new dir>` (base model: `--condition base`); then `scripts/phase5/build_transfer_matrix.py` | `results/phase5/`, `reports/phase5/` |
| 6 | `scripts/phase6/README.md` (gradient measurement, PCGrad training, evaluation, comparison) | `results/phase6/`, `reports/phase6/` |
| 7 (preparation) | `scripts/phase7/extract_adapter_representations.py`, `scripts/phase7/outlier_dimensions.py`, `scripts/phase7/compute_phase7_cka.py` | `results/phase7/representations/{en,hi,bn,multi}/`, `results/phase7/cka/analysis_12runs*/` |

The Phase 5 trainer does not refuse to overwrite: give it a new `--output-dir`. Phase 3 (`src/evaluation/`) is legacy code with known evaluation bugs and is not part of the reproduction path.

