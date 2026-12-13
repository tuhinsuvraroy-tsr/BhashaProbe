# BhashaProbe: Scientific Validity and Limitations

*Final research dossier, document 4 of 6. What the final-programme evidence can and cannot support. Numbers are from `FINAL_RESULTS.md` and the files it cites.*

## 1. What is solid

| Claim | Why it is solid |
|---|---|
| Every trained adapter except the control improves every language on FLORES devtest (Phase 5 and Experiments A/B, 5 seeds) | Large effects (seed means 0.09–0.26 BPB) with seed SDs ≤ 0.023; exact reproduction of Phase 5 numbers; independent recomputation |
| At matched per-language exposure and an identical learning-rate trajectory, the multilingual adapter is slightly **worse** than the matching monolingual adapter on HI (−0.0070 BPB) and BN (−0.0043), in 5 / 5 seeds each | Paired by seed, same data order (99.9–100% shared sentences), same initialisation, same LR at every update; holds for corpus and mean-sentence BPB, with and without the first token, leave-one-seed-out and in both seed subsets |
| On EN, the same multilingual deficit (−0.0064) comes **entirely from the first predicted token** after `[EOS]` (+0.0005, p_holm = 0.38, without it) | Same forward pass; the first-token diagnostic was predeclared |
| The Phase 5 "positive transfer at matched exposure" was an artifact of the learning-rate schedule | Experiment A replaces the mid-run checkpoint comparison; the sign reverses once the schedule is matched |
| Cross-language transfer from monolingual training is large: HI-only and BN-only reach 79% of EN-only's gain on EN; EN-only reaches 68% (HI) and 62% (BN) of the in-language gain | 5 seeds, SD of the ratio ≤ 0.04 except HI→BN |
| HI→BN is the weakest and least stable direction (42% of BN-only's gain, seed SD 0.10) | 5 seeds; consistent with Phase 5 |

## 2. The token-shuffled control does not measure shared adaptation for Hindi and Bengali

This is the most important limitation of the final programme.

**Design intent (predeclared).** Permuting tokens within each sentence keeps the token multiset, length, script, format and update schedule, and destroys word order. The control's gain would estimate the "shared adaptation" (format, domain, optimisation) without language-specific sequential structure.

**What happened.** The control *damaged* the model: −0.009 BPB on EN, **−0.566 on HI and −0.782 on BN** (5 / 5 seeds each). Control-adjusted quantities are therefore dominated by the control's damage: E3 = +0.19 (EN), +0.82 (HI), +1.00 (BN); E5 minus control = +0.74 to +0.92 for HI/BN targets.

**Why (post hoc data audit, `results/phase7/integrity/token_shuffled_control_audit.json`).** Qwen3-4B uses byte-level BPE. In the training data:

| Language | Tokens that are fragments of a UTF-8 character | Shuffled sentences that are invalid UTF-8 | Characters lost (U+FFFD after decoding) |
|---|---:|---:|---:|
| EN | 0.0% | 0.0% | 0.0% |
| HI | 50.1% | 99.8% | 29.3% |
| BN | 66.0% | 99.9% | 37.9% |

For English the control does what it was designed to do: it removes word order. For Hindi and Bengali it also breaks characters, so the model is trained on malformed byte sequences; its own validation NLL on that data stays high (≈4.4 / 4.0 nats per token for HI / BN after 200k tokens, against ≈1.2–1.3 for natural HI/BN text in the multilingual reference at 100k tokens). The control is thus **not comparable across scripts**, and for HI and BN it is not a neutral baseline but an adversarial one.

**Consequences.**
- E3, E4 and the control-adjusted E5 are reported as predeclared, but **for HI and BN targets they cannot be interpreted as language-specific transfer**. They measure mostly the damage done by training on broken byte sequences.
- For the EN target the control is closer to its intent, but it still trained on garbled HI/BN, so even there it is a "format + domain + EN bag-of-tokens + broken Indic bytes" condition, not a pure shared-adaptation estimate. Its EN gain is about zero (−0.009), i.e. this control produced no shared EN improvement.
- **H1 (shared adaptation explains much of the transfer) cannot be quantified with this control** and remains open. H2 can be assessed only for the EN target, with this caveat.
- As the directive requires, the control was **not replaced after the results were seen**. A character-preserving variant (e.g. permuting whole words or grapheme clusters) or the domain-matched unrelated-language control would be the appropriate next control; neither was run.
- The flaw was foreseeable from the tokenizer and was not caught before the runs. The builder documented that subword pieces inside words are shuffled, but did not check character integrity for byte-level pieces.

## 3. Limitations of the matched-exposure comparison (E2)

- **Effective batch size is not matched** (predeclared). A multilingual update averages ≈2,100 tokens, a monolingual one ≈700. At equal learning rate and update count, the in-language gradient is undiluted in the monolingual run and is one third of the token-averaged gradient in the multilingual run (Adam's normalisation changes, but does not remove, this difference). E2 therefore measures "L alone vs L plus the other two languages in every update, at equal L exposure and LR trajectory". It cannot separate interference from the other languages from the difference in batch composition and gradient noise.
- **The effect is small**: 0.004–0.007 BPB, i.e. 2–3% of the in-language gain (0.19–0.26). It is consistent across seeds, so it is statistically clear, but its practical size is modest.
- **Exposure is matched, total compute is not**: the multilingual run processes three times as many tokens. The equal-total-token comparison (E6, Phase 5, n = 3) is the complementary view: there multilingual is 0.010–0.018 below each specialist on its own language.

## 4. Statistical limitations

- **n = 5 seeds** per condition (n = 3 for E6). Paired t-tests assume roughly normal seed-level differences; this cannot be checked with 5 values, so every seed value is reported. The E2 signs are 5 / 5 in all three languages, which is the most robust summary (sign test p = 0.0625 per language, two-sided; the t-tests are the predeclared primary analysis).
- **Holm correction** is applied within each predeclared family only, not across families.
- **The FLORES-article bootstrap** measures test-set sampling uncertainty only (281 articles). Sentences are never treated as training replications.
- **CKA–transfer relation**: 6 directed pairs, of which the base-CKA predictor has only 3 distinct values. Correlations with exact permutation p-values are exploratory; the smallest attainable two-sided p-value with 6 points is 2/720 ≈ 0.003, and with many band × estimator × dimension variants, chance correlations are expected. No confirmatory claim is made.

## 5. Measurement limitations

- **Single model** (Qwen3-4B), **single LoRA configuration** (r 8, q/v), **single domain** (Samanantar), **single evaluation set** (FLORES-200 devtest), **three languages**, **one small budget** (66.7k tokens per language). No claim generalises beyond this setting.
- **Precision and hardware**: fp16 base weights on Apple MPS. The Phase 7 trainer is bit-identical to the Phase 5 trainer in the recorded smoke test, but run-to-run determinism of MPS kernels was not tested across full runs. Heavy memory swapping changed run durations, not the computation.
- **Corpus BPB is dominated by long sentences**; mean per-sentence BPB is reported as a robustness check and agrees in sign and approximate size for E2.
- **First-token effect.** The `[EOS] + sentence` format makes the first predicted token a language-identification step. Any comparison of multilingual vs monolingual adapters on corpus BPB includes it. The EN part of E2 disappears without it.
- **Representation geometry** uses mean-pooled hidden states of 997 FLORES-dev sentences. Linear CKA is dominated by outlier dimensions (0, 4, 21; rule fixed on the base model). Pooling choice matters (including the `[EOS]` marker inflates CKA). CKA is descriptive: it shows similarity up to rotation and scale, not mechanism. Linear CKA is also biased upward in small samples (base values rise by 0.03–0.10 at 25% of the documents; `results/phase7/statistics/cka_sensitivity.json`), so absolute values are comparable only at the same sample size, and the base-model ordering HI–BN > EN–HI is clearly separated only with 75% or more of the sentences.
- **Gradients** were measured at one checkpoint (the Phase 5 multilingual seed-42 final adapter), on 3 subsets of 8,192 tokens per language. They are a snapshot, not dynamics. **H5 (gradient-conflict dynamics) cannot be tested with the existing data**; testing it would need gradient measurements during training, which is outside the scope lock.
- **Layer-0 `v_proj` dominance.** In the stored Phase 6A gradients, layer-0 `v_proj` carries 56–77% of each language's squared gradient norm (EN 0.774, HI 0.578, BN 0.565; `results/phase7/statistics/gradient_validation.json`). Excluding layer 0, the EN–HI and EN–BN cosines are close to zero (−0.07, −0.06). The "gradient conflict" is therefore mostly a single-module phenomenon.
- **Data**: train/validation templated near-duplicates (mostly EN) make validation NLL slightly optimistic; no FLORES contamination was found; translation-level overlap was not checked.

## 6. Provenance limitations

- Phases 4r–6 recorded a commit (`54802fb`) that did not contain their code; byte-identity with `b1473b6` was verified after the fact. All final-programme runs record a commit that contains their code (`7ee9941` or `514ae0b`).
- The control audit and the independent verification were written after the results; both are labelled as such and change no result.

## 7. What would be needed to close the open questions (not done; scope lock)

- **H1/H2**: a control whose damage is comparable across scripts — character-preserving shuffling (word or grapheme level) or the domain-matched unrelated-language control (Tamil was proposed; needs a download).
- **E2 mechanism**: a monolingual arm with the multilingual effective batch size (e.g. 2,100 in-language tokens per update at one third the updates, or gradient-norm matching) to separate interference from batch composition.
- **H3/H4**: more language pairs; with 3 languages the relation rests on 6 points.
- **H5**: gradient measurements at several checkpoints during training.
