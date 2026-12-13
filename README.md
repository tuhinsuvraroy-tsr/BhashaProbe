# BhashaProbe

Cross-lingual transfer, gradient conflict and representation geometry when a multilingual decoder model is adapted with a small LoRA budget to English, Hindi and Bengali.

**Research question.** How do gradient geometry and representation geometry across English, Hindi and Bengali relate to positive and negative cross-language transfer when Qwen3-4B is fine-tuned with LoRA?

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`; fp16 base weights, fp32 LoRA, Apple MPS |
| Adaptation | LoRA r 8, α 16, dropout 0.05 on `q_proj`/`v_proj` (36 layers); causal LM on `[EOS] + sentence`; AdamW 2e-4 |
| Languages | English (EN), Hindi (HI), Bengali (BN) |
| Training data | Samanantar samples: EN 15,929, HI 7,986, BN 8,009 training sentences |
| Evaluation | FLORES-200 devtest (1,012 sentences per language); corpus bits per byte (BPB) |
| Geometry | Mean-pooled hidden states of 997 FLORES-200 dev sentences; linear and debiased CKA over 37 hidden states |
| Replication | Training seed is the unit of inference: 3 seeds (Phases 5–6), 5 seeds (final programme) |

## Experiments

| Phase | What | Report |
|---|---|---|
| 1–3 | Data preparation and zero-shot baselines | `reports/phase3/`, `reports/data_quality/` |
| 4r | Base-model CKA and repaired gradient extraction | `reports/phase7/cka_analysis.md` |
| 5 | EN-only, HI-only, BN-only and multilingual LoRA, 200k tokens, 3 seeds; transfer matrix | `reports/phase5/` |
| 6 | Gradient conflict at the trained multilingual adapter; PCGrad vs identical control | `reports/phase6/` |
| 7 | Adapter representation geometry; final programme: schedule-matched monolingual runs (A), 5-seed multilingual reference (B), token-shuffled control (C), representations and CKA (D), gradient validation (E) | `docs/RESULTS.md`, `reports/final_research_dossier/` |

The final programme's design and tests were committed before any of its runs (`reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md`).

## Main results

Five seeds, corpus BPB gain over the base model (`docs/RESULTS.md`):

- **Transfer is large in every direction.** HI-only and BN-only adapters reach 79% of the EN-only gain on English. HI→BN is weakest (42% of BN-only's gain on BN).
- **At matched per-language exposure and an identical learning-rate schedule, multilingual training is slightly worse than monolingual training** on every language (EN −0.0064, HI −0.0070, BN −0.0043; 5 / 5 seeds each). The English part of the deficit is entirely the first predicted token.
- **The token-shuffled control failed for Hindi and Bengali.** Byte-level tokenization splits their characters, so shuffling produced invalid text. Control-adjusted transfer is therefore not interpretable for those targets (`docs/LIMITATIONS.md` §2).
- **Representation similarity does not predict transfer** across the 6 directed pairs (all exact p ≥ 0.34).
- **The measured EN–HI/EN–BN gradient conflict sits almost entirely in layer-0 `v_proj`.** PCGrad changes BPB by ≈0.05%.

Hypothesis-by-hypothesis assessment: `reports/final_research_dossier/FINAL_RESEARCH_DOSSIER.md` §3.

## Repository layout

```
configs/    experiment configurations (Phase 3, 6, 7)
data/       raw and processed data (git-ignored); manifests and checksums tracked
docs/       methodology, reproducibility, results, limitations, repository structure, preserved artifacts
reports/    per-phase reports, audits, final research dossier
results/    run outputs by phase; weights, arrays and per-sentence outputs git-ignored
scripts/    maintained code, by phase (index: scripts/README.md)
src/        original Phase 1–4 code, kept as the record of Phase 3/4 results (legacy; src/README.md)
tests/      unit tests (synthetic data and tiny models)
```

Details: `docs/REPOSITORY_STRUCTURE.md`.

## Installation

Python 3.14.6 on macOS with Apple silicon (MPS). The code also runs on CUDA or CPU, but all results were produced on MPS in fp16; on CUDA it selects bfloat16 where supported, which is a different numerical configuration.

```bash
python3.14 -m venv venv
venv/bin/pip install -r requirements-lock.txt
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```

`requirements-lock.txt` is the exact environment of Phases 5–7; `requirements.txt` lists the directly used packages. The model must be in the local Hugging Face cache at the revision above; every load is offline.

## Reproduction

```bash
venv/bin/python -B -m pytest                                    # unit tests
venv/bin/python -B scripts/phase7/run_final_programme.py --list # status of the 70 final-programme jobs
venv/bin/python -B scripts/phase7/final_statistics.py --help
```

Data preparation, every training and evaluation command, and artifact verification: `docs/REPRODUCIBILITY.md`. Methodology and statistical procedures: `docs/EXPERIMENTAL_METHODOLOGY.md`.

## Evaluation

`BPB = Σ NLL / (ln 2 · Σ UTF-8 bytes)` over all sentences of a language; transfer `T = BPB_base − BPB_model`. Comparisons are paired by training seed with t-tests and Holm correction within predeclared families; a FLORES-article bootstrap measures test-set uncertainty only.

## Limitations

One model, one LoRA configuration, one training domain, one evaluation set, three languages and a small budget. The shared-adaptation control is uninterpretable for Hindi and Bengali. Effective batch size differs between the matched monolingual and multilingual runs. The CKA–transfer analysis rests on 6 directed pairs. Gradients were measured at one checkpoint. Full list: `docs/LIMITATIONS.md`.

## Citation

No citation file or licence has been added yet (see `reports/REPOSITORY_CLEANUP_REPORT.md`, remaining issues).
