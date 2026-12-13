# Results

Results of the predeclared final programme (Experiments A–E; plan: `reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md`), with the earlier phases summarised in §0. Read with `docs/LIMITATIONS.md`, in particular its §2 on the token-shuffled control.

## 0. Earlier phases (summary)

| Phase | Result | Detail |
|---|---|---|
| 3 | Zero-shot baselines of Qwen3-4B. The XorQA numbers and part of the XQuAD numbers are invalid because of evaluation bugs; no conclusion uses Phase 3. | `reports/phase3/baseline_metrics.csv`; `reports/audits/BHASHAPROBE_CODEBASE_AUDIT.md` §6 |
| 4 (original) | The gradient measurement is invalid: it was taken at LoRA initialisation, where `lora_A` gradients are zero. The CKA computation is correct. | audit §7–9 |
| 4r | Base-model CKA on 997 FLORES-dev sentences. With outlier dimensions 0/4/21 excluded, HI–BN 0.670, EN–HI 0.629, EN–BN 0.593 (mean over 37 hidden states). With all dimensions the EN pairs drop to ≈0.43–0.45 because of one outlier dimension. | `reports/phase7/cka_analysis.md` §2–3 |
| 5 | 200k-token LoRA runs, 3 seeds: every condition improves every language. At equal total budget, multilingual is 0.010–0.018 BPB below each specialist (= E6 below). The matched-exposure comparison based on mid-run checkpoints is superseded by Experiment A (§2). | `reports/phase5/transfer_matrix.csv`, `reports/phase5/transfer_analysis.md` |
| 6 | Gradient conflict at the trained multilingual adapter: EN–HI −0.51, EN–BN −0.44, HI–BN +0.44 (cosine). PCGrad vs an identical control: BPB lower by 0.0003–0.0005 in 9 / 9 seed-language cells (≈0.05%). | `reports/phase6/PHASE6_RESULTS.md` |

**Conventions.**
- **Metric:** corpus bits per byte (BPB) on FLORES-200 devtest (1,012 sentences per language).
- **Transfer:** `T = BPB_base − BPB_model`; positive means improvement. Base BPB: EN 1.2156, HI 0.8906, BN 0.8689.
- **Statistics:** mean ± SD over 5 training seeds (42, 123, 2026, 7, 3407) unless stated. 95% CIs are t-based (df = 4); p-values are Holm-adjusted within their family.
- **Sources:**
  - main analysis: `results/phase7/statistics/final/final_statistics.json` and its CSVs;
  - independent recomputation: `results/phase7/integrity/independent_verification.json`, which agrees on every value checked.

## 1. Transfer matrices (E1)

`results/phase7/statistics/final/transfer_matrix_{mean,sd}.csv`; figure `figures/transfer_matrix_mean.png`.

| Trained on ↓ / evaluated on → | EN | HI | BN |
|---|---|---|---|
| A: EN-only (66.7k tokens) | **0.1855 ± 0.0021** | 0.1772 ± 0.0055 | 0.1372 ± 0.0063 |
| A: HI-only (66.7k) | 0.1469 ± 0.0019 | **0.2618 ± 0.0004** | 0.0933 ± 0.0227 |
| A: BN-only (66.7k) | 0.1469 ± 0.0013 | 0.1766 ± 0.0093 | **0.2203 ± 0.0009** |
| B: multilingual (200k = 3 × 66.7k) | 0.1791 ± 0.0018 | 0.2548 ± 0.0007 | 0.2160 ± 0.0002 |
| C: token-shuffled control (200k) | −0.0093 ± 0.0063 | −0.5658 ± 0.0141 | −0.7821 ± 0.0155 |

**Every A and B adapter improves every language in every seed.**
- **Cross-language gain relative to the in-language gain** (`cross_to_own_ratio`):

  | Direction | Ratio (mean ± SD) |
  |---|---|
  | HI→EN | 0.792 ± 0.015 |
  | BN→EN | 0.792 ± 0.014 |
  | EN→HI | 0.677 ± 0.021 |
  | BN→HI | 0.675 ± 0.036 |
  | EN→BN | 0.623 ± 0.029 |
  | HI→BN | **0.423 ± 0.102** |

- **HI→BN is the weakest and most seed-dependent direction.** Its per-seed values range from 0.070 to 0.119 BPB.
- **The control makes every language worse in every seed.** This is explained in §4.

## 2. Matched-exposure comparison (E2), the primary test

`T_multi(L) − T_{L-only}(L)`, paired by seed.
- **What is matched:** the per-language exposure (≈66.7k tokens), the number of optimizer updates, the learning rate at every update, the LoRA initialisation and the data order.
- **What is not matched:** the effective batch size.
- Figure: `figures/e2_paired_differences.png`.

| L | Mean difference | 95% CI | d_z | Seeds < 0 | p_holm |
|---|---:|---|---:|---:|---:|
| EN | −0.0064 | [−0.0088, −0.0040] | −3.3 | 5 / 5 | 0.0017 |
| HI | −0.0070 | [−0.0082, −0.0057] | −6.8 | 5 / 5 | 0.0003 |
| BN | −0.0043 | [−0.0054, −0.0032] | −4.8 | 5 / 5 | 0.0008 |

**Result:** at matched exposure and an identical schedule, multilingual training is slightly **worse** than training on the language alone. The deficit is 2–3% of the in-language gain.
- The FLORES-article bootstrap interval excludes zero for all 15 seed × language differences.
- This reverses the Phase 5 matched-exposure comparison, which used a mid-run checkpoint of a 200k-token schedule. Its advantage for multilingual training came from the learning-rate schedule.

**Robustness** (`robustness` in `final_statistics.json`):

| Variant | EN | HI | BN |
|---|---|---|---|
| Corpus BPB (primary) | −0.0064 | −0.0070 | −0.0043 |
| Mean per-sentence BPB | −0.0077 (5 / 5 < 0) | −0.0070 (5 / 5) | −0.0047 (5 / 5) |
| **Excluding the first predicted token** | **+0.0005** (p_holm 0.38; 4 of 5 seeds > 0) | −0.0047 (5 / 5; p_holm 0.0008) | −0.0039 (5 / 5; p_holm 0.0010) |
| Leave-one-seed-out means (range) | −0.0070 to −0.0058 | −0.0072 to −0.0066 | −0.0047 to −0.0041 |
| Phase 5 seeds (42/123/2026) / new seeds (7/3407) | −0.0072 / −0.0052 | −0.0066 / −0.0075 | −0.0041 / −0.0046 |

**The English deficit comes entirely from the first predicted token**, the token right after `[EOS]`, where the model must guess the language.
- The EN-only adapter learns that a sentence starts in English; the multilingual adapter cannot know which language comes next.
- Excluding that token, multilingual and EN-only training are indistinguishable on English.
- For Hindi and Bengali, about two thirds of the deficit (HI) and nearly all of it (BN) remain without the first token.

## 3. Equal-total-token comparison (E6; Phase 5, n = 3, unchanged)

At 200k tokens each (the monolingual run sees three times more of its language), multilingual training is below each specialist:

| L | Difference | p_holm |
|---|---|---|
| EN | −0.0182 | 0.012 |
| HI | −0.0117 | 0.004 |
| BN | −0.0099 | 0.004 |

This comparison is reported separately and is not combined with E2.

## 4. Token-shuffled control (E3, E4, E5-adjusted)

**Control gain (E4):**

| Language | Gain | 95% CI | Seeds < 0 |
|---|---:|---|---:|
| EN | −0.0093 | [−0.0171, −0.0015] | 5 / 5 |
| HI | −0.5658 | [−0.583, −0.548] | 5 / 5 |
| BN | −0.7821 | [−0.801, −0.763] | 5 / 5 |

**Control-adjusted multilingual gain (E3)**, i.e. multilingual minus control:

| Language | Difference | 95% CI |
|---|---:|---|
| EN | +0.188 | [0.180, 0.197] |
| HI | +0.821 | [0.803, 0.838] |
| BN | +0.998 | [0.979, 1.017] |

**E5 minus control:** +0.156 for both HI→EN and BN→EN; +0.74 to +0.92 for every direction whose target is HI or BN. All p_holm < 1e-5.

**These control-adjusted numbers are not estimates of language-specific transfer for HI or BN.** A post hoc data audit (`results/phase7/integrity/token_shuffled_control_audit.json`; the control itself was not changed) shows the reason:
- In Qwen3-4B's byte-level tokenization, a large share of Hindi and Bengali tokens are fragments of a single UTF-8 character: 50.1% (HI) and 66.0% (BN), against 0% for English.
- Permuting tokens therefore makes 99.8% (HI) and 99.9% (BN) of shuffled sentences invalid UTF-8, and turns 29% and 38% of their characters into replacement characters.
- So the control trains the model to predict broken byte sequences in exactly those scripts. Its validation NLL on its own data stays at ≈4.4 (HI) and ≈4.0 (BN) nats per token.
- For English the control removes only word order, and the result is no shared gain (−0.009).

**What the control does show:**
1. Without natural word order, this training recipe produces **no** improvement on English (E4 EN ≈ 0, slightly negative). Within this control, the English gains of the A and B adapters therefore depend on natural sequential structure, not on format or vocabulary statistics alone.
2. Corrupting a script at the character level is strongly harmful to that script and only mildly harmful to the others: EN −0.009 while HI and BN are corrupted.

The control **cannot** quantify how much of the cross-language transfer is shared adaptation (H1). The reason is in `docs/LIMITATIONS.md` §2.

## 5. Directed monolingual transfer (E5)

| Direction | T (mean) | 95% CI | Seeds > 0 |
|---|---:|---|---:|
| EN→HI | 0.1772 | [0.170, 0.184] | 5 / 5 |
| EN→BN | 0.1372 | [0.129, 0.145] | 5 / 5 |
| HI→EN | 0.1469 | [0.145, 0.149] | 5 / 5 |
| HI→BN | 0.0933 | [0.065, 0.121] | 5 / 5 |
| BN→EN | 0.1469 | [0.145, 0.148] | 5 / 5 |
| BN→HI | 0.1766 | [0.165, 0.188] | 5 / 5 |

- **All six directions are positive** (p_holm ≤ 0.0008).
- **The asymmetry between Hindi and Bengali is strong:** BN-only training improves Hindi almost twice as much as HI-only training improves Bengali (0.177 vs 0.093).
- **These are total transfers:** shared and language-specific components are not separated (§4).

## 6. Representation geometry (Experiment D)

**Scope:** 34 adapter runs plus the base model, on 997 FLORES-dev sentences, 37 hidden states.
- Main analysis (outlier dimensions 0/4/21 excluded): `results/phase7/cka/final_excl_dims_0_4_21/`.
- All dimensions: `results/phase7/cka/final_all_dims/`.

**Checks:**
- The 12 Phase 5 adapter runs reproduce the earlier analysis exactly (max difference 0.0 over 1,332 values, linear and debiased).
- Numerical checks pass: self-CKA = 1, exact symmetry, centred Gram rows sum to ≈1e-13.
- **Within-run permutation null** (1,000 permutations, max-T over 111 layer × pair units): rejected in **3,774 / 3,774** units across all 34 runs. Cross-language alignment is far above chance everywhere. This does not order the pairs.

**Cross-language linear CKA, mean over hidden states 0–36 (outlier dimensions excluded; mean ± seed SD; final hidden state in parentheses):**

| Model | EN–HI | EN–BN | HI–BN |
|---|---|---|---|
| Base | 0.629 (0.452) | 0.593 (0.473) | 0.670 (0.544) |
| A: EN-only | 0.630 ± 0.002 (0.506) | 0.594 ± 0.001 (0.431) | 0.677 ± 0.002 (0.495) |
| A: HI-only | 0.647 ± 0.002 (0.548) | 0.601 ± 0.001 (0.238) | 0.676 ± 0.002 (0.274) |
| A: BN-only | 0.642 ± 0.001 (0.299) | 0.615 ± 0.001 (0.534) | 0.686 ± 0.001 (0.343) |
| B: multilingual | 0.645 ± 0.001 (0.562) | 0.608 ± 0.001 (0.535) | 0.694 ± 0.001 (0.626) |
| C: control | 0.502 ± 0.005 (0.263) | 0.449 ± 0.003 (0.264) | 0.522 ± 0.005 (0.358) |

**Change from the base, by band** (`cross_language_cka_change_by_band.csv`; 5 / 5 seeds agree in sign unless noted):

| Model | Early 1–9 | Middle 10–27 | Late 28–36 |
|---|---|---|---|
| A: EN-only | −0.005 to −0.006 (all pairs) | −0.001 (EN–HI, 2+ / 3−) to +0.010 | +0.004 to +0.014 |
| A: HI-only | −0.005 to 0.000 | +0.018 to +0.023 | EN–HI **+0.040**; EN–BN −0.007; HI–BN **−0.017** |
| A: BN-only | −0.002 to −0.004 | +0.022 to +0.029 | EN–BN **+0.043**; EN–HI +0.011; HI–BN +0.012 |
| B: multilingual | −0.003 | +0.018 to +0.028 | +0.027 to +0.047 |
| C: control | −0.012 to −0.016 | **−0.175 to −0.202** | **−0.154 to −0.213** |

**Patterns** (descriptive):
1. **Fine-tuning on natural text barely changes the overall cross-language geometry.** Changes are at most 0.05 and seed SDs at most 0.01.
   - Early layers become slightly less aligned.
   - Middle layers become slightly more aligned, in every condition except EN-only's EN–HI pair (−0.001, mixed signs).
2. **Monolingual Indic training aligns its own language with English in late layers,** while the other Indic language moves away. At the final state, HI-only lowers EN–BN CKA from 0.473 to 0.238 and HI–BN from 0.544 to 0.274. BN-only lowers EN–HI from 0.452 to 0.299.
   - Base-vs-adapter CKA at the final state shows the cause: the **untrained** Indic language's representation moves the most. Under HI-only, BN's CKA with the base is 0.534; under BN-only, HI's is 0.521. The trained language moves less (0.85–0.89).
3. **Multilingual training raises all three late-layer alignments;** HI–BN at the final state goes from 0.544 to 0.626.
4. **The control disrupts the geometry.** Middle and late cross-language CKA falls by 0.15–0.21, and HI and BN move far from the base: base-vs-adapter CKA in the late layers is 0.59 (HI) and 0.55 (BN), and 0.39 at the final state. This mirrors its damage in §4.
5. **With all dimensions**, absolute values are lower for EN pairs and noisier (seed SD up to 0.023 for the multilingual model). The outlier dimension 4 dominates English at states 17–33, as documented in `reports/phase7/cka_analysis.md`. The final-state values are identical with and without exclusion, because the outlier dimensions do not dominate there.

## 7. CKA–transfer relation (H3, H4; exploratory)

`results/phase7/statistics/cka_transfer_relation.json`.
- **Observations:** the 6 directed pairs, with the seed-mean `T_{A→B}` from Experiment A.
- **Predictors:**
  - base CKA(A, B), which is symmetric, so it has only 3 distinct values;
  - the adapter-induced change ΔCKA_A(A, B).
- **Variants:** each predictor per band (early, middle, late, final state, all states), with all dimensions and with outlier dimensions excluded.
- **p-values:** exact permutation tests over the 720 orderings.

| Predictor | Pearson r range over the 10 variants | Smallest p_exact |
|---|---|---|
| Base CKA(A, B) | −0.34 to −0.05 | 0.50 |
| ΔCKA_A(A, B) | −0.21 to +0.48 | 0.34 |

**No band, estimator or dimension choice shows an association between representation similarity and transfer.**
- The base-CKA correlations are all slightly **negative**: HI–BN has the highest base CKA yet the weakest direction (HI→BN).
- With 6 points this analysis has little power, so "no association found" is not "no association". It is reported as predeclared, without selection.

## 8. Gradients, CKA and transfer, consolidated (Experiment E)

The stored Phase 6A gradients pass all 48 validation checks (`results/phase7/statistics/gradient_validation.json`). The gradients were measured at the Phase 5 multilingual seed-42 adapter on 3 × 8,192 tokens per language.

| Pair | Gradient cosine (all LoRA) | Cosine without layer 0 | Layer-0 `v_proj` cosine | Phase 6B fraction of updates with negative cosine | Base CKA (excluding outlier dimensions; final state) | T A→B / B→A (Experiment A) |
|---|---:|---:|---:|---:|---|---|
| EN–HI | −0.512 | −0.066 | −0.738 | 0.617 | 0.629 (0.452) | 0.177 / 0.147 |
| EN–BN | −0.444 | −0.062 | −0.644 | 0.592 | 0.593 (0.473) | 0.137 / 0.147 |
| HI–BN | **+0.441** | +0.094 | +0.705 | 0.094 | **0.670** (0.544) | **0.093** / 0.177 |

- **The gradient conflict is concentrated in layer-0 `v_proj`.** That module carries 77% (EN), 58% (HI) and 57% (BN) of each language's squared gradient norm. Without layer 0, all three cosines are near zero.
- **The only pair with aligned gradients and the highest representation similarity (HI–BN) contains the weakest transfer direction (HI→BN),** and the strongest Indic-to-Indic one (BN→HI).
- **With 3 pairs, none of this is a test.** Gradient-conflict *dynamics* (H5) were not measured: gradients exist at one checkpoint only.

## 9. CKA sensitivity to sample size and layer selection

`results/phase7/statistics/cka_sensitivity.json`.
- **Method:** document-level subsamples of 25%, 50% and 75% of the 281 FLORES-dev documents, 200 draws each. Linear CKA is recomputed on the drawn sentences.

**1. Absolute CKA depends on the sample size.** Linear CKA has a finite-sample upward bias.

Base model, outlier dimensions excluded, early band:

| Pair | Full sample | 25% subsample mean | 25% range | 75% subsample mean |
|---|---:|---:|---|---:|
| EN–HI | 0.398 | 0.487 | [0.465, 0.511] | 0.410 |
| HI–BN | 0.453 | 0.525 | — | 0.462 |

- The full-sample value lies outside the 25% range.
- Absolute CKA values are therefore comparable only at a fixed sample size. Every comparison here uses the same 997 sentences.

**2. Pair ordering in the base model.**
- **Outlier dimensions excluded:** the middle-band ordering HI–BN (0.788) > EN–HI (0.766) > EN–BN (0.731) is clearly separated only at 75%: HI–BN [0.781, 0.800] vs EN–HI [0.763, 0.779]. At 50% and 25% the HI–BN and EN–HI ranges overlap (25%: [0.793, 0.836] vs [0.786, 0.819]).
- **All dimensions:** the EN-pair middle-band values swing widely, from 0.42 to 0.80 at 25%, depending on whether the few sentences behind outlier dimension 4 are drawn. This confirms that the all-dimension English values are not stable.

**3. Adapter-induced changes (Experiment A, outlier dimensions excluded).**

| Change | Effect at the 25% subsample |
|---|---|
| Large changes: final-state drops of 0.15–0.27 (e.g. HI-only HI–BN −0.270, range [−0.328, −0.237]); late-band gains of +0.04 (HI-only EN–HI, BN-only EN–BN) | Keep their sign across all draws |
| Small changes: early band (≈ −0.005) and EN-only middle band (≈ 0.00) | Ranges include zero |

At 75% every change larger than 0.005 in absolute value keeps its sign. The descriptive patterns in §6 rest on the large changes.

**4. Layer selection.** §6 and §7 report every predeclared band (early, middle, late, final state, all states). The CKA–transfer conclusion (§7) is the same in every band.
