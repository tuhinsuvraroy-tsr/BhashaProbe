# BhashaProbe: Final Research Dossier

*Document 6 of 6: the entry point to the dossier. It is a research record for a later writing session, **not** a manuscript: it has no abstract, introduction, related work or discussion section, and makes no novelty claim (no literature review has been done).*

| Document | Content |
|---|---|
| `PROJECT_STATUS_AND_METHODOLOGY.md` | Question, hypotheses, phase history, fixed configuration, final-programme design |
| `EXPERIMENT_COMPLETION_REPORT.md` | What ran, verification, deviations, completion gates |
| `FINAL_RESULTS.md` | All results of Experiments A–E with sources |
| `SCIENTIFIC_VALIDITY_AND_LIMITATIONS.md` | What the evidence can and cannot support; the control's failure mode |
| `REPRODUCIBILITY_GUIDE.md` | Environment, commands, expected outputs, integrity checks |
| `FINAL_RESEARCH_DOSSIER.md` | This summary and the hypothesis assessment |

## 1. Research question (unchanged)

How do gradient geometry and representation geometry across English, Hindi and Bengali relate to positive and negative cross-language transfer when Qwen3-4B is adapted with a small LoRA budget?

## 2. Main findings (Qwen3-4B, LoRA r 8 q/v, Samanantar, FLORES-200 devtest, corpus BPB, 5 seeds)

1. **Cross-language transfer from monolingual training is large and positive in all six directions.**
   - HI-only and BN-only adapters reach 79% of the English gain of an EN-only adapter.
   - EN-only reaches 68% (HI) and 62% (BN) of the in-language gain.
   - **HI→BN is the weakest and least stable direction**: 42% of the in-language gain, seed SD 0.10. BN→HI is nearly twice as strong.
2. **At matched per-language exposure and an identical learning-rate schedule, multilingual training is slightly worse than monolingual training on every language** (EN −0.0064, HI −0.0070, BN −0.0043 BPB; 5 / 5 seeds each; p_holm ≤ 0.002).
   - The size is 2–3% of the in-language gain.
   - The Phase 5 "positive transfer at matched exposure" was a learning-rate-schedule artifact.
3. **The English part of that deficit is entirely the first predicted token.** Without that token, multilingual and EN-only are indistinguishable on English (+0.0005, p = 0.38). The Hindi and Bengali deficits remain (−0.0047, −0.0039, 5 / 5 seeds).
4. **The token-shuffled control failed as a shared-adaptation control for Hindi and Bengali.**
   - Byte-level tokenization splits 50–66% of their tokens inside characters, so shuffling produced invalid text (99.8–99.9% of sentences).
   - The control damaged HI and BN by 0.57 and 0.78 BPB. Control-adjusted transfer is therefore uninterpretable for those targets.
   - For English it produced no gain (−0.009). The English improvements therefore need natural word order, not just format and vocabulary statistics.
5. **Fine-tuning on natural text changes cross-language representation geometry only slightly** (band means ≤ 0.05).
   - Monolingual Indic training aligns its language with English in late layers and pushes the **other** Indic language's final-state representation away from the base.
   - Multilingual training raises all late-layer alignments.
   - The control disrupts the geometry (−0.15 to −0.21).
6. **Representation similarity does not predict transfer here.**
   - Across 6 directed pairs, every band, estimator and dimension choice gives |r| ≤ 0.48, with exact p ≥ 0.34.
   - Base CKA correlates slightly *negatively*: HI–BN is the most similar pair and contains the weakest direction.
7. **The measured gradient conflict (EN–HI, EN–BN cosine ≈ −0.5) is a layer-0 `v_proj` phenomenon.**
   - Excluding layer 0, the cosines are near zero.
   - The one aligned pair (HI–BN) contains the weakest transfer direction.
   - PCGrad (Phase 6) gave a consistent but negligible improvement (≈0.05% of BPB).

## 3. Hypothesis assessment

Categories: **Supported**, **Partially supported**, **Not supported** (tested, no evidence for it), **Rejected** (tested, evidence against it), **Not testable** (with the evidence available).

| ID | Hypothesis | Assessment | Evidence | Main caveat |
|---|---|---|---|---|
| H1 | Shared adaptation (format, domain, optimisation) explains a substantial part of the cross-language improvement | **Not testable** with the executed control. Where testable (EN target), **not supported**. | Control gain on EN ≈ 0 (−0.009), so no shared EN gain without word order (`FINAL_RESULTS.md` §4). For HI and BN the control corrupts characters (§4; `SCIENTIFIC_VALIDITY_AND_LIMITATIONS.md` §2). | The EN result is under a control that also trained on corrupted Indic text. A character-preserving or unrelated-language control is needed. |
| H2 | Language-specific transfer remains after adjusting for the control | **Partially supported**: EN target only | HI→EN and BN→EN minus the control = +0.156 BPB (5 / 5 seeds, p_holm < 1e-5). Because the control's EN gain is ≈ 0, this equals the total transfer into English. | Not interpretable for HI or BN targets. "Language-specific" here means "not explained by format and bag-of-tokens training with this control", not a causal decomposition. |
| H3 | Representation similarity is associated with language-specific transfer | **Not supported** | 20 predeclared variants; every exact permutation p ≥ 0.34; base-CKA correlations all slightly negative (`FINAL_RESULTS.md` §7) | 6 directed pairs, 3 distinct base-CKA values: low power. Run with total transfer as the outcome, because the control-adjusted transfer is uninterpretable. |
| H4 | That association depends on the layer band | **Not supported** | No band shows an association (early, middle, late, final state, all states) | Same as H3. The *geometry change itself* does depend on the band (early −, middle +, late ±), but not its relation to transfer. |
| H5 | Gradient-conflict dynamics relate to representation change | **Not testable** | Gradients exist at one checkpoint only (Phase 6A); no dynamics were measured | Would need gradient measurements during training (outside the scope lock) |
| P6 | Removing conflicting gradient components (PCGrad) improves multilingual fine-tuning | **Not supported as a meaningful effect** | 9 / 9 seed-language cells improve by 0.0003–0.0005 BPB (≈0.05%); mechanism not established (Phase 6) | Consistent direction but negligible size |
| P5 | Phase 5 claim: at matched exposure, multilingual training beats monolingual (positive transfer) | **Rejected** | With the schedule matched, multilingual is worse on every language (E2, 15 / 15 seed-language pairs) | Effective batch size differs (≈2,100 vs ≈700 tokens per update) |

## 4. What can be stated with confidence

- In this setting, training on any one of EN, HI or BN improves the other two substantially. HI→BN is the exception: it transfers weakly and unstably.
- Adding the other two languages to every update, at fixed exposure and schedule, costs each language a small, consistent amount (2–3% of its gain). For English, that cost lies only in the sentence-initial language-identification token.
- Neither base-model representation similarity nor its change under fine-tuning orders the language pairs by transfer.
- The measured cross-language gradient conflict sits almost entirely in one module (layer-0 `v_proj`). Removing it (PCGrad) does not matter in practice.

## 5. What remains open (not done; scope lock)

- **H1 and H2 for the Indic targets** need a control whose damage is comparable across scripts: word- or grapheme-level shuffling, or the domain-matched unrelated-language control (needs a download).
- **The cause of the E2 deficit** (interference vs batch composition) needs a monolingual arm with the multilingual batch size.
- **H3 and H4** need more language pairs; **H5** needs gradient measurements during training.
- **Phase 3** XorQA/XQuAD evaluation bugs remain unrepaired and unused.

## 6. Provenance

- **Analysis plan:** predeclared and committed (`0b43c52`) before any final-programme run.
- **Runs:** all 70 queue jobs verified. Runs record commits `7ee9941` and `514ae0b`, whose training, evaluation and extraction code is identical.
- **Verification:** independent recomputation agrees on every checked value; adapter hashes match across training, evaluation and representations (22 / 22).
- **Post hoc additions, labelled as such:** the control data audit, the independent verification and the E2 figure.
- **Hashes of all outputs:** `reports/final_research_dossier/OUTPUT_MANIFEST.sha256` (tracked files) and `ARTIFACT_MANIFEST.tsv` (git-ignored artifacts).
