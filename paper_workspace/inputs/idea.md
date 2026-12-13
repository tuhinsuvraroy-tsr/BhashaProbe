# BhashaProbe — Research Brief (not a manuscript)

> **Status (2026-12-13): out of date.** Written on 2026-12-07, before the final programme (Phase 7, Experiments A–E). Several statements here are superseded, most importantly the matched-exposure comparison: with the learning-rate schedule matched, multilingual training is slightly *worse* than monolingual training. Use `docs/RESULTS.md`, `docs/LIMITATIONS.md` and `reports/final_research_dossier/FINAL_RESEARCH_DOSSIER.md` as the current record.

*Status: evidence summary and plan for a future writing session. Hypotheses are labelled UNTESTED. No novelty is claimed: no literature review has been done and `refs.bib` is empty.*

## Problem Statement

When a multilingual decoder language model (Qwen3-4B) is adapted with a small LoRA budget (200,000 predicted tokens) to English, Hindi and Bengali, training on one language changes performance on the others. The original question:

> How do gradient geometry and representation geometry across languages relate to positive and negative cross-language transfer?

The evidence so far reframes it. Every training condition improves every language, and most of the improvement appears to be shared across languages. The open problem is to separate shared adaptation (format, domain, optimisation) from language-specific transfer, and to find out whether gradient or representation geometry explains the language-specific part.

## Core Hypothesis

All UNTESTED unless stated otherwise:

- **H1.** A substantial part of the cross-language improvement comes from shared adaptation (the `[EOS]+sentence` format, the Samanantar domain, optimisation), not from language-specific transfer.
- **H2.** Language-specific transfer remains after adjusting for an appropriate control.
- **H3.** Representation similarity between two languages is associated with their language-specific transfer.
- **H4.** That association depends on the layer.
- **H5.** Gradient-conflict dynamics during fine-tuning relate to how representations change.

A hypothesis that has been **tested and not supported as a meaningful effect**: removing conflicting gradient components with PCGrad improves multilingual transfer. The improvement was consistent but about 0.05% of BPB, and its mechanism was not established.

## Proposed Methodology (High-Level Technical Approach)

1. **Fine-tune under controlled conditions:**
   - monolingual (EN, HI, BN) and multilingual LoRA runs with an identical recipe;
   - an equal-total-budget comparison, plus an equal-per-language-exposure comparison with learning-rate schedules matched to each run's budget;
   - control conditions: a word-order-shuffled diagnostic control (ready); a same-domain unrelated-language control (needs data).
2. **Measure transfer:** compute total transfer per training language A and evaluation language B as the corpus bits-per-byte improvement on FLORES-200 devtest, and control-adjusted transfer as the difference from the control's transfer. This is an operational, not causal, decomposition.
3. **Measure geometry:** linear and debiased CKA between languages and between base and adapted models, at every hidden state, on aligned FLORES-200 dev sentences, with document-level bootstrap and permutation nulls.
4. **Analyse:** relate the control-adjusted transfer to geometry statistics across language pairs and layers. The training seed is the unit of replication (≥5 seeds planned), with multiple-comparison correction.

## Expected Contribution

If the planned experiments work as designed:
- a measured split between shared adaptation and language-specific cross-lingual transfer for small-budget LoRA fine-tuning on EN/HI/BN;
- a documented, controlled negative result for gradient surgery (PCGrad) in this setting;
- an evidence-based test of whether representation geometry predicts the language-specific part.

Whether any of this is novel must be established by a literature review.

## Current Evidence

Exact numbers and source paths are in `experimental_log.md`.

- Every Phase 5 condition improved every language relative to the base model.
- HI-only and BN-only training improved English by about three quarters as much as EN-only training did.
- At matched per-language exposure, multilingual training beat monolingual training, i.e. positive transfer. This comparison is confounded by the learning-rate schedule.
- A one-seed pilot re-trained EN-only on 66,667 tokens with a schedule matched to that budget. It improved English by 0.010 more than the confounded mid-run checkpoint, about half of multilingual training's apparent advantage. Multilingual still led by 0.013 on English. This needs more seeds.
- At the trained multilingual adapter, EN–HI and EN–BN gradients conflicted (cosine about −0.5) while HI–BN aligned (about +0.44). The conflict was concentrated in layer-0 `v_proj`.
- PCGrad versus an identical control: lower BPB in 9 of 9 seed-language cells, by 0.0003–0.0005 (about 0.05%).
- In the base model, HI–BN representations are more similar (mean linear CKA 0.65) than EN–HI (0.45) or EN–BN (0.43). Most of this gap comes from one outlier hidden dimension that dominates the English representations at hidden states 17–33. Excluding the three base-model outlier dimensions leaves HI–BN 0.67, EN–HI 0.63 and EN–BN 0.59.
- **Fine-tuning changes cross-language representation geometry only slightly** (12 adapters, 3 seeds; outlier dimensions excluded):
  - band-averaged changes are at most 0.05, with seed SDs ≤ 0.005;
  - cross-language CKA falls slightly in the early layers and rises in the middle layers.
- **The largest change is at the final hidden state.** HI-only and BN-only training lower HI–BN similarity there by 0.25–0.30; multilingual training raises it by 0.08. This is an association, not a tested explanation of the weak HI↔BN transfer.

## Known Limitations

- **Scale:** three languages, one model, one LoRA configuration, one domain and one evaluation set (FLORES-200).
- **Seeds:** three per condition so far, so inference is weak.
- **Controls:** no shared-adaptation control has been run yet. The domain-matched control needs new data.
- **Hardware:** fp16 on Apple MPS.
- **Provenance:** the code for Phases 4r–6 was committed after the runs. Byte-identity with the commit was verified.
