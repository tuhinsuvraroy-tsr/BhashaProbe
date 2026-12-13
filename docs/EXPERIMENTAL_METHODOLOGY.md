# Experimental Methodology

Research question, hypotheses, phase history, fixed configuration and the design of the final programme. Every number comes from a file named next to it.

## 1. Research question (unchanged)

> How do gradient geometry and representation geometry across English, Hindi and Bengali relate to positive and negative cross-language transfer when a multilingual decoder model (Qwen3-4B) is adapted with a small LoRA budget?

The evidence up to Phase 6 reframed the question in one way: every training condition improves every language, so most of the measured "transfer" could be shared adaptation (format, domain, optimisation) rather than language-specific transfer. The final programme was designed to separate the two. The question itself was not changed.

**Hypotheses** (from `reports/phase7/PHASE7_DESIGN.md`; assessed in `reports/final_research_dossier/FINAL_RESEARCH_DOSSIER.md`):

| ID | Hypothesis |
|---|---|
| H1 | Shared adaptation (format, domain, optimisation) explains a substantial part of the cross-language improvement. |
| H2 | Language-specific transfer remains after adjusting for the control. |
| H3 | Representation similarity between two languages (base CKA, or its change in fine-tuning) is associated with their language-specific transfer. |
| H4 | That association depends on the layer band. |
| H5 | Gradient-conflict dynamics relate to representation change during fine-tuning. |
| P6 | (tested in Phase 6) Removing conflicting gradient components with PCGrad improves multilingual fine-tuning. |

## 2. Phase history and status

| Phase | Content | Status | Main record |
|---|---|---|---|
| 1–2 | Data download and preparation: Samanantar (training pool), FLORES-200 (evaluation and analysis), IndicGenBench; leakage checks | Complete, with gaps documented in the codebase audit | `reports/audits/BHASHAPROBE_CODEBASE_AUDIT.md` §5; `reports/data_quality/` |
| 3 | Zero-shot baselines | Partially valid. XorQA and part of XQuAD have evaluation bugs. **Out of scope** for the final programme and not used by any conclusion. | `reports/phase3/`; audit §6 |
| 4 | Original gradient extraction and CKA | Gradient measurement **invalid** (taken at LoRA initialisation, where `lora_A` gradients are exactly zero). CKA computation correct. | audit §7–9 |
| 4r | Repaired gradient extractor and base-model CKA (37 hidden states, FLORES-dev, 997 aligned sentences) | Complete; reproduced exactly in Phase 7 | `results/phase4_repaired/`; `reports/phase7/cka_analysis.md` |
| 5 | LoRA fine-tuning EN-only, HI-only, BN-only, multilingual × seeds 42/123/2026, 200k predicted tokens each; FLORES-devtest transfer matrix | Complete; the EN seed-42 evaluation was corrected (it had scored a pilot adapter) | `reports/phase5/transfer_matrix.{csv,json}`, `transfer_analysis.md` |
| 6 | 6A gradient conflict at the trained multilingual adapter; 6B/6C PCGrad vs identical control, 3 seeds | Complete | `reports/phase6/PHASE6_RESULTS.md`, `PHASE6_LIMITATIONS.md` |
| 7 (prep) | Adapter representations and CKA for the 12 Phase 5 adapters; outlier-dimension sensitivity; comparison-B pilot | Complete | `reports/phase7/cka_analysis.md`; `reports/phase7_preparation/FINAL_COMPLETION_REPORT.md` |
| 7 (final programme) | Experiments A–E under the master directive | See `EXPERIMENT_COMPLETION_REPORT.md` | `reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md` (predeclared) |

## 3. Fixed technical configuration (all phases from 5 onward)

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`; base weights fp16 on Apple MPS (M4, 16 GB); LoRA parameters fp32 |
| LoRA | r 8, α 16, dropout 0.05, `q_proj` and `v_proj` on all 36 layers (2,949,120 trainable values) |
| Objective | causal LM on `[EOS] + sentence`; every text token predicted; no terminal EOS; max length 512 |
| Optimiser | AdamW, lr 2e-4, weight decay 0.01, gradient clipping 1.0; loss summed over tokens, gradient divided by the tokens in the update |
| Schedule | LambdaLR, linear warm-up over 2 updates, linear decay planned over 98 updates (`ceil(200000/2048)`) |
| Training data | `data/processed/phase5/` (Samanantar): train EN 15,929, HI 7,986, BN 8,009 sentences; validation EN 1,942, HI 989, BN 963. No example is recycled within a run. |
| Evaluation data | FLORES-200 devtest, 1,012 sentences per language, 281 source articles |
| Representation data | FLORES-200 dev, 997 aligned sentences, mean-pooled text tokens (marker excluded), 37 hidden states |

## 4. Metrics

- **Corpus bits per byte (primary):** `BPB = Σ NLL / (ln 2 · Σ UTF-8 bytes)` over all 1,012 sentences of a language. It is comparable across scripts, unlike per-token NLL.
- **Transfer:** `T_{A→B} = BPB_base(B) − BPB_model(B)`. Positive means the model trained on A improved language B.
- **Secondary:** mean per-sentence BPB; mean NLL per token; token and byte counts; BPB excluding the first predicted token (diagnostic for the `[EOS]` format effect). All come from the same forward pass as the primary metric.
- **CKA:** linear CKA (Kornblith et al. form) and debiased linear CKA (unbiased HSIC), between languages on aligned sentences, per hidden state. Sensitivity: outlier dimensions 0, 4 and 21 excluded (rule fixed on the base model only: variance share > 5%).
- **Gradients (Phase 6A):** cosine similarity of flattened token-weighted LoRA gradients per language, norm ratio, per-module decomposition.

## 5. Final-programme design (Experiments A–E)

Predeclared and committed (`0b43c52`) before any run: `reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md`. Summary:

**A. Schedule-matched monolingual (EN, HI, BN × seeds 42, 123, 2026, 7, 3407; 15 runs).**
- 66,667 predicted tokens: the per-language exposure of the multilingual run.
- Exactly N_s optimizer updates, where N_s is the multilingual run's update count for that seed (95 for seed 42, 96 otherwise). Update k is taken when the cumulative token count first reaches k·66,667/N_s.
- Same LambdaLR schedule (98/2) and therefore the same learning rate at every update as the multilingual run. The learning rate is logged at every update.
- Language L uses its multilingual stream seed, so it sees 99.9–100% of the same sentences in the same order as in the multilingual run (`results/phase7/manifests/schedule_targets.json`).
- LoRA initialisation identical across conditions for a seed (hash-checked; equals the Phase 6 seed-42 initial hash).
- **Not matched:** effective batch size. Matched monolingual updates average ≈700 tokens; multilingual updates ≈2,100 tokens from three languages.
- This replaces the Phase 5 mid-run checkpoint comparison, which was confounded by the learning-rate schedule (a 66.7k-token checkpoint of a 200k-token schedule has not decayed). It does not "stop the 200k schedule early".

**B. Multilingual reference (5 seeds).** Seeds 42, 123, 2026: the Phase 5 adapters, validated by an exact model-free replay of the sampler and by checkpoint integrity, re-evaluated with the extended evaluator. Seeds 7 and 3407: trained with the identical Phase 5 recipe (200k tokens, 2,048 tokens per update).

**C. Token-shuffled control (5 seeds).** The B recipe on `data/processed/phase7/token_shuffled/`: each sentence's tokens (after truncation to 511) are permuted within the sentence with a fixed shuffle seed (20261211). Token count and multiset per sentence are preserved and the `[EOS]` prefix is kept, so update boundaries, token counts and learning rates are identical to B of the same seed. Natural word order, and with it most syntax and lexical-sequence information, is destroyed. The control was fixed before any result and was not changed after.

**D. Representation geometry.** The repaired extractor on every new adapter (A, B seeds 7/3407, C); linear and debiased CKA with permutation nulls, bootstrap, outlier-dimension and layer-band sensitivity, document subsamples; the CKA–transfer relation over the 6 directed pairs.

**E. Gradients.** The stored Phase 6A gradients are validated (48 checks) and consolidated with CKA and transfer; the repaired Phase 4 extractor was not re-run because the validation found no gap (`results/phase7/statistics/gradient_validation.json`).

**Estimands** (corpus BPB, unit of inference = training seed):

| ID | Quantity |
|---|---|
| E1 | Transfer matrices for A, B and C per seed; mean and SD |
| E2 | Matched-exposure comparison `T_multi(L) − T_{L-only}(L)`, paired by seed (n = 5) |
| E3 | Control-adjusted multilingual gain `T_multi(L) − T_ctrl(L)`, paired by seed |
| E4 | Control gain `T_ctrl(L)` |
| E5 | Directed monolingual transfer `T_{A→B}` (A ≠ B) and `T_{A→B} − T_ctrl(B)` (conservative; the control is budget-matched to B, not to A) |
| E6 | Phase 5 equal-total-token comparison (200k mono vs 200k multi, n = 3), kept separate and unchanged |

**Tests:** two-sided paired (E2, E3) or one-sample (E4, E5) t-tests over seeds (df = 4), Holm correction within each family; all individual seed values reported. FLORES-article bootstrap (281 articles) as test-set uncertainty only. CKA–transfer correlations over 6 directed pairs with exact permutation p-values (720 orderings), exploratory only.

## 6. Run validity

A training run counts only when its manifest is complete, the saved adapter reloads to exactly the live parameters (finite, LoRA-B non-zero), its update count equals the target, its token budget is met without recycling and its per-update log is complete. An evaluation counts only when all 3 × 1,012 sentences are scored in order with ids and text matched to the base, the adapter hash equals the training manifest's and every LoRA tensor is verified as loaded, and the tokenizer equals the base tokenizer. A run may be excluded only for failing these checks, never for its result. The queue driver (`scripts/phase7/run_final_programme.py`) applies these checks to every job and records them in `results/phase7/manifests/queue_log.jsonl`.

## 7. Software and hardware

Python 3.14, PyTorch with the MPS backend, Transformers and PEFT at the versions in `requirements-lock.txt`; Apple M4, 16 GB unified memory, macOS. Every run records its package versions, git commit, data hashes and adapter hashes in its own metadata. All runs of the final programme record commit `7ee9941` or later, which contains the code that produced them.
