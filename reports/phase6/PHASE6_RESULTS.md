# Phase 6 Results: Gradient Conflict and PCGrad

*Written 2026-12-07 from the saved artifacts. Every number below was recalculated from the files cited next to it (see `audit_readonly/PHASE6_COMPLETION_AUDIT.md` for the independent recalculation). Code: commit `b1473b6`; run-level provenance: [`PHASE6_RUN_MANIFEST.json`](PHASE6_RUN_MANIFEST.json).*

**Bottom line.** PCGrad gave a small improvement that points the same way in every seed and language: corpus BPB fell by 0.0003–0.0005 (about 0.05%). The evidence does **not** establish that removing gradient conflict caused this improvement, and it does not show that gradient conflict caused negative transfer. See [`PHASE6_LIMITATIONS.md`](PHASE6_LIMITATIONS.md).

---

## 1. Research question

How do gradient geometry and representation geometry across English, Hindi and Bengali relate to positive and negative cross-language transfer when Qwen3-4B is fine-tuned with LoRA? Phase 6 asked two narrower questions:

- **6A:** Do the language-specific gradients conflict, and where?
- **6B/6C:** Does removing conflicting gradient components (PCGrad) improve multilingual fine-tuning compared with an otherwise identical control?

## 2. Setup

| Item | Value | Source |
|---|---|---|
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`, fp16 on Apple MPS (M4, 16 GB); adapters fp32 | `configs/phase6/pcgrad.yaml`, run metadata |
| LoRA | r 8, alpha 16, dropout 0.05, `q_proj` + `v_proj` on all 36 layers (2,949,120 trainable values) | same |
| Data | Phase 5 Samanantar splits: train EN 15,929, HI 7,986, BN 8,009 sentences; validation EN 1,942, HI 989, BN 963 | `data/processed/phase5/`, hashes in run metadata |
| Objective | causal LM on `[EOS] + sentence`; every text token scored, no terminal EOS; max length 512 | `scripts/phase5/train_lora.py`, `scripts/phase6/train_pcgrad.py` |
| Optimiser | AdamW, lr 2e-4, weight decay 0.01, clip 1.0, linear warm-up (2 updates) then linear decay planned over 98 updates; 2,048 predicted tokens per update | config |
| Budget | 200,000 predicted tokens in total (≈66.7k per language), not per language | config |
| Evaluation | FLORES-200 devtest, 1,012 sentences per language, corpus BPB = ΣNLL / (ln 2 · Σbytes) | `scripts/phase6/evaluate_pcgrad.py` |

## 3. Phase 6A: gradient conflict at the trained multilingual adapter

**Method** (`scripts/phase6/measure_gradients.py`, outputs in `results/phase6/gradients/`):
- **Checkpoint:** the Phase 5 multilingual seed-42 adapter `results/phase5/multi/seed_42/final_200093_tokens` (SHA-256 `e9f6e7ae…`).
- **Data:** 3 disjoint subsets of exactly 8,192 predicted tokens per language, from the validation split.
- **Model state:** eval mode (dropout off), with no optimiser created. The base weights and adapter weights were verified unchanged.
- **Gradients:** token-weighted, flattened in one parameter order. Similarities were computed in float64.

**Cosine similarity between language gradients** (mean of 3 subsets, [min, max]; `gradient_metrics.csv`):

| Scope | EN–HI | EN–BN | HI–BN |
|---|---|---|---|
| All LoRA parameters | −0.512 [−0.576, −0.474] | −0.444 [−0.492, −0.415] | +0.441 [+0.402, +0.481] |
| `q_proj` only | +0.030 | −0.003 | +0.063 |
| `v_proj` only | −0.535 | −0.467 | +0.471 |
| LoRA-A / LoRA-B | −0.684 / −0.499 | −0.641 / −0.441 | +0.641 / +0.434 |
| All except layer 0 (subset 0) | −0.067 | −0.057 | +0.101 |

- **Signal check:** two subsets of the *same* language agree well: EN +0.81, HI +0.63, BN +0.59.
- **Gradient size:** the EN gradient is 2.1–2.2× larger than HI's or BN's.
- **Layers** (`layerwise_gradient_metrics.csv`, 36 layers × 2 modules × 3 pairs):
  - Layer-0 `v_proj` holds 76% (EN), 70% (HI) and 54% (BN) of the squared gradient norm. The whole-model conflict is therefore mostly a layer-0 `v_proj` phenomenon.
  - `v_proj` EN–HI has a negative mean cosine in 22 of 36 layers, but the mean over layers is only −0.061, with a minimum of −0.738 at layer 0.
- **Interpretation:** at this converged point the averaged gradient is small (norm 0.16–0.19, against 0.39–0.41 for each language). Negative cosines between the languages are therefore partly expected.

## 4. Phase 6B: PCGrad implementation and design

- **PCGrad** (`scripts/phase6/pcgrad.py`, unchanged, SHA-256 `181f537c…`):
  - Each language gradient `g_i` is projected against the *original* gradient of each other language `g_j`, in a seeded random order: when `g_i·g_j < 0`, `g_i ← g_i − (g_i·g_j/‖g_j‖²) g_j`.
  - The order seed is `seed × 1000003 + update`.
  - The projected gradients are combined weighted by tokens, `Σ (N_l/N) g_l'`. This equals the ordinary mixed-batch gradient when nothing is projected.
- **Each update** (`scripts/phase6/train_pcgrad.py`):
  1. Three per-language token-weighted gradients are computed at the same weights. The LoRA state hash is checked before and after.
  2. Projection is applied (PCGrad arm only; the control logs what it *would* project).
  3. The gradients are combined and clipped at 1.0.
  4. Exactly one AdamW step is taken.
- **Data order:** an exact model-free replay of the Phase 5 multilingual stream. It was verified against the Phase 5 logs: totals, per-language counts and all 4 validation points match.
- **Pairing:** for each seed, control and PCGrad share the starting LoRA weights (hash), the update plan (hash), data, configuration and dropout RNG. They are **bit-identical until PCGrad first projects** (update 19 for seed 42, update 22 for seeds 123 and 2026).

## 5. The six training runs

| Method | Seed | Tokens (EN / HI / BN) | Updates | Conflicting updates (EN–HI / EN–BN / HI–BN) | Projections | Training time |
|---|---|---|---:|---|---:|---:|
| Control | 42 | 200,093 (66,630 / 66,699 / 66,764) | 95 | 55 / 56 / 7 | 237 logged, not applied | 8,555 s |
| Control | 123 | 200,138 (66,648 / 66,665 / 66,825) | 96 | 61 / 55 / 13 | 257 logged, not applied | 4,156 s |
| Control | 2026 | 200,007 (66,638 / 66,690 / 66,679) | 96 | 61 / 59 / 7 | 252 logged, not applied | 5,203 s |
| PCGrad | 42 | 200,093 | 95 | 56 / 55 / 7 | 236 | 5,268 s |
| PCGrad | 123 | 200,138 | 96 | 62 / 54 / 13 | 258 | 4,132 s |
| PCGrad | 2026 | 200,007 | 96 | 61 / 60 / 8 | 255 | 5,484 s |

Sources: `results/phase6/pcgrad/<method>/seed_<s>/{run_metadata.json, update_log.jsonl}`.

- **Applying the projection costs nothing extra** in this design, because both arms compute the per-language gradients. Wall-clock differences reflect machine load. Peak memory was not measured.
- **Clipping never triggered:** the combined gradient norm averaged 0.46–0.50.
- **The conflict appears late in training:** the average EN–HI cosine was +0.42 over the first 10 updates and −0.09 to −0.15 over the last 10. PCGrad did not reduce how often later gradients conflicted.

## 6. Evaluation (Phase 6C)

Protocol (`scripts/phase6/evaluate_pcgrad.py`):
- Full FLORES devtest, 1,012 sentences per language, in the same order as the Phase 5 base evaluation.
- The Phase 5 `score()` function, with no truncation and no skipped sentences.
- Each adapter's hash is checked before evaluation.

**Corpus BPB** (`results/phase6/pcgrad/evaluation/<method>_seed<s>/summary.json`; base from `results/phase5/evaluation/base/`):

| Method | Seed | EN | HI | BN |
|---|---|---:|---:|---:|
| Base | – | 1.215568 | 0.890569 | 0.868911 |
| Control | 42 | 1.033551 | 0.635840 | 0.652969 |
| Control | 123 | 1.036006 | 0.635654 | 0.653105 |
| Control | 2026 | 1.038169 | 0.635719 | 0.652603 |
| PCGrad | 42 | 1.032881 | 0.635534 | 0.652601 |
| PCGrad | 123 | 1.035668 | 0.635265 | 0.652808 |
| PCGrad | 2026 | 1.037712 | 0.635261 | 0.652352 |

**Improvement over base** (BPB(base) − BPB(model)), mean ± SD over 3 seeds:

| Method | EN | HI | BN |
|---|---|---|---|
| Control | 0.17966 ± 0.00231 | 0.25483 ± 0.00009 | 0.21602 ± 0.00026 |
| PCGrad | 0.18015 ± 0.00242 | 0.25522 ± 0.00016 | 0.21632 ± 0.00023 |

## 7. PCGrad versus control

Δ = BPB(control) − BPB(PCGrad); positive means PCGrad is better (`comparison/comparison.json`):

| Language | Δ per seed (42, 123, 2026) | Mean ± SD | Paired t (df 2) | Holm-adjusted p | Sentences where PCGrad is better |
|---|---|---|---|---|---|
| EN | +0.00067, +0.00034, +0.00046 | +0.00049 ± 0.00017 | 5.04, p = 0.037 | 0.037 | 67–81% |
| HI | +0.00031, +0.00039, +0.00046 | +0.00038 ± 0.00008 | 8.75, p = 0.013 | 0.036 | 74–84% |
| BN | +0.00037, +0.00030, +0.00025 | +0.00031 ± 0.00006 | 8.91, p = 0.012 | 0.036 | 71–77% |

**How large is this?**
- The effect is 0.05–0.06% of BPB and 0.14–0.27% of the gain over the base model.
- It recovers about 3% of the gap between the multilingual run and the full 200k monolingual runs.
- PCGrad also had lower validation NLL on the 128-sentence monitoring sets in all 9 final cases.

**A comparison with no real difference, for reference.** Phase 5 multilingual and the new control use the same algorithm, differing only in dropout masks and summation order:
- Their differences are EN +0.00015, HI −0.00018 and BN −0.00007, in mixed directions.
- Their per-seed article-bootstrap intervals still exclude zero in 7 of 9 cases.
- **So the per-seed intervals measure test-sentence sampling only, not training noise. The seed is the unit of inference.**

PCGrad's change to the weights (‖ΔW_PCGrad − ΔW_control‖ = 0.08–0.09) is about 7× smaller than that noise-only difference (0.57–0.68). Yet it produced BPB differences that were at least as large and always in the same direction. That suggests a small systematic effect.

## 8. What can and cannot be concluded

| Claim | Status |
|---|---|
| PCGrad and control differ only by the projection | Verified (bit-identical before the first projection; fairness checks pass) |
| PCGrad lowered corpus BPB in all 9 seed × language cells | Observed |
| The improvement is statistically reliable | Suggestive: 3 seeds, paired t with 2 degrees of freedom, chosen after seeing the data |
| The improvement is practically meaningful | No (≈0.05% BPB) |
| Removing gradient conflict caused the improvement | Not established: no matched-perturbation control |
| Gradient conflict caused negative transfer | Not supported: token-matched Phase 5 comparisons suggest positive transfer, and no negative transfer was shown |
