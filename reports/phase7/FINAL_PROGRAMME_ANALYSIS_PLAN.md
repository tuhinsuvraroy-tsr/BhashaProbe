# Final Programme: Predeclared Design and Analysis Plan

**Status.** Written and committed on 2026-12-11, before any Experiment A–C run was trained or evaluated. The results must be analysed exactly as stated here. A deviation is allowed only for a documented defect, and every deviation is listed in `reports/final_research_dossier/EXPERIMENT_COMPLETION_REPORT.md`.

**Scope.** This plan executes the final programme of the master directive: Experiments A–E. It adds no other experiment.

## 1. Fixed elements

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`, fp16 on Apple MPS (the Phase 5 configuration; no precision change) |
| LoRA | r 8, α 16, dropout 0.05, `q_proj` and `v_proj`, all 36 layers |
| Objective | `[EOS]` + sentence; every text token predicted; no terminal EOS; max length 512 |
| Optimiser | AdamW, lr 2e-4, weight decay 0.01, gradient clipping 1.0; loss summed over tokens, gradient divided by the tokens in the update |
| Schedule | Phase 5 multilingual LambdaLR: 98 planned updates, 2 warm-up updates, linear decay. A run stops after its own number of updates, as Phase 5 did. |
| Training data | `data/processed/phase5` (Samanantar). No new data. No example is recycled; the planner aborts if a stream would recycle. |
| Evaluation data | FLORES-200 devtest, 1,012 sentences per language, 281 articles |
| Seeds | 42, 123, 2026, 7, 3407 |

**Seed-specific update counts** come from an exact model-free replay of the Phase 5 sampler: `results/phase7/manifests/schedule_targets.json`. For seeds 42, 123 and 2026 the replay matches the Phase 5 run metadata and logs exactly, and the Phase 6 replay counts.

| Seed | 42 | 123 | 2026 | 7 | 3407 |
|---|---:|---:|---:|---:|---:|
| Multilingual optimizer updates N_s | 95 | 96 | 96 | 96 | 96 |

## 2. Experiments

**A. Schedule-matched monolingual (15 runs: 3 languages × 5 seeds).**
- **Budget and updates:** 66,667 predicted tokens; exactly N_s updates, update k taken when the cumulative token count first reaches k·66,667/N_s. Same schedule, warm-up and per-update learning rates as the multilingual run of the same seed.
- **Data order:** language L uses the stream seed it has in the multilingual run (seed + 0 / 1009 / 2018), so it sees 99.9–100% of the same sentences in the same order.
- **Initialisation:** the LoRA initialisation is identical across conditions for a given seed (checked by hash).
- **Not matched: the effective batch size.** A multilingual update averages ≈2,100 tokens from three languages; a matched monolingual update averages ≈700 tokens from one. Equal updates and equal per-language exposure therefore do **not** mean identical optimisation.

**B. Multilingual reference (5 seeds).**
- **Seeds 42, 123, 2026:** the Phase 5 adapters, validated by the replay and by checkpoint integrity, and re-evaluated with the extended evaluator.
- **Seeds 7 and 3407:** newly trained with the same recipe (`--update-rule phase5`, 2,048 tokens per update, 200,000 tokens).

**C. Token-shuffled control (5 seeds).** The multilingual reference recipe on `data/processed/phase7/token_shuffled`:
- each sentence's text tokens are permuted within the sentence (fixed shuffle seed 20261211);
- the token multiset and length are preserved, so the update boundaries, token counts and learning rates are identical to B of the same seed.

**D. Representations.** The repaired extractor runs on every new adapter (A, B seeds 7 and 3407, C) using the Phase 4r FLORES-dev sentences, pooling and all 37 hidden states.

**E. Gradients.** The Phase 6A gradient artifacts are validated and consolidated, not re-run (§5).

The 66,667-token, 33-update comparison-B pilot of 2026-12-07 used a different schedule. It is **not** part of Experiment A and is reported as a pilot only. The word-shuffled data of 2026-12-07 is superseded by the token-shuffled control and is not used.

## 3. Estimands (corpus BPB on FLORES-200 devtest; T = BPB_base − BPB_model, positive = improvement)

| ID | Quantity | Unit of inference |
|---|---|---|
| E1 | Transfer matrices `T_{A→B}`: matched monolingual (A), multilingual (B), control (C), per seed; mean, SD | seed |
| E2 | **Matched-exposure comparison:** `D_L = T_multi(L) − T_{L-only}(L)` for L ∈ {EN, HI, BN}, paired by seed | seed (n = 5) |
| E3 | **Control-adjusted multilingual gain:** `T_multi(B) − T_ctrl(B)`, paired by seed | seed |
| E4 | Control gain `T_ctrl(B)` itself, i.e. what token statistics, format, domain and optimisation produce without natural word order | seed |
| E5 | Directed monolingual cross-language transfer `T_{A→B}`, A ≠ B, and the directive's control-adjusted form `T_{A→B} − T_ctrl(B)` (see the caveat below) | seed |
| E6 | Equal-total-token comparison (Phase 5, 200k monolingual vs 200k multilingual, seeds 42/123/2026), kept separate and unchanged | seed (n = 3) |

**Caveat for E5 (predeclared).**
- The control is matched to the *multilingual* reference: 200k tokens in total, 66.7k per language, including shuffled tokens of language B.
- A matched monolingual run of language A sees 66.7k tokens of A only.
- `T_{A→B} − T_ctrl(B)` therefore subtracts an adaptation that contains in-language (shuffled) exposure to B and three times the total budget. It is a conservative, methodological estimate, **not** a causal decomposition.
- E3 is the comparison the control is designed for.

## 4. Statistical procedures

**Primary tests (seed level):**
- E2 and E3: two-sided paired t-test over 5 seeds. H0: mean paired difference = 0; H1: ≠ 0.
  - Assumes approximately normal seed-level differences; with n = 5 this cannot be checked meaningfully, so all 5 individual seed values are reported as well.
  - Effect size: mean difference and d_z, with a t-based 95% CI (df = 4).
  - Holm correction within each family of 3 languages.
- E4 and E5: one-sample t over seeds, with Holm correction within families of 3 (E4) and 6 directed pairs (E5).

**Secondary:**
- A FLORES-article bootstrap (2,000 resamples of the 281 articles; article groups recovered from the original FLORES URLs) for each trained model and for each paired difference. This measures **test-set sampling uncertainty only**. Sentences are never treated as training replications.

**CKA–transfer relationship (exploratory):**
- **Observations:** the 6 directed language pairs, with seed-averaged `T_{A→B}` from Experiment A.
- **Predictors:**
  - the base-model CKA of the pair (symmetric, so only 3 distinct values);
  - the adapter-induced change ΔCKA_A(A,B), which differs by direction.
  - Each predictor is computed per layer band (early 1–9, middle 10–27, late 28–36, final state 36), both linear and debiased, and with all dimensions and with outlier dimensions 0/4/21 excluded.
- **Statistics:** Pearson and Spearman correlations with an exact permutation p-value (all 720 permutations of 6 points).
- **Not a test:** with 6 points, of which 3 share a predictor value, none of this is a confirmatory test. No significance is claimed from layers or sentences.

**Gradient consolidation (descriptive, 3 unordered pairs):** the Phase 6A cosine, norm ratio and layer-0 `v_proj` share; the Phase 6B negative-cosine frequency; CKA; the transfer in both directions.

**Robustness** (each reported next to the primary result):
1. corpus vs mean per-sentence BPB;
2. BPB excluding the first predicted token, a diagnostic for EOS/format effects;
3. leave-one-seed-out;
4. Phase 5 seeds only (42/123/2026) vs new seeds only (7/3407);
5. CKA: layer band, final state, linear vs debiased, outlier dimensions;
6. CKA sentence subsamples of 25/50/75% of the FLORES-dev documents, 200 draws each.

## 5. Experiment E decision

The repaired Phase 4 gradient extractor (`scripts/phase4_repaired/`) computes per-language LoRA gradients. Phase 6A already measured these on the real model at the trained multilingual adapter, with the repaired gradient code path, matched 8,192-token subsets and fixed parameter order.

Experiment E will:
- re-validate the stored Phase 6A gradients: ordering, finiteness, non-zero LoRA-A and LoRA-B, objective, token budgets, subset independence, model and adapter state;
- run the Phase 4-repaired gradient extractor on the real model only if that validation finds a gap that Phase 6A does not cover.

The decision and its evidence are recorded in the completion report.

## 6. Run validity and exclusion

**A training run counts only if** its run manifest says complete and:
- the checkpoint integrity check passes (saved tensors equal the live parameters, all finite, LoRA-B non-zero);
- the update count equals its target;
- the token budget is met with no recycling;
- the per-update log is complete.

**An evaluation counts only if:**
- all 3 × 1,012 sentences are scored in order, with ids and text matched to the base;
- the adapter hash equals the training manifest's, and every saved LoRA tensor was verified as loaded;
- the tokenizer is identical to the base tokenizer.

**Failures and exclusion:**
- A failing job is retried once, after preserving its partial output.
- A run is excluded **only** for failing these checks, never because of its results.
- Every exclusion is reported.
