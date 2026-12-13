# Phase 7 Experimental Design

> **Status:** design of 2026-12-07, before the final programme. The executed design is `reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md`; the scripts this document plans around (`run_phase7_training.py`, `compare_schedule_matched.py`, `build_control_data.py`) produced only the pilot and the unused word-shuffled data, and `transfer_decomposition.py` was removed unused.

**Status:** designed and implemented as infrastructure. One lightweight pilot has been run: comparison B, EN-only, seed 42 (§4a). No other Phase 7 training has been run. Machine-readable version: [`configs/phase7/experiment_design.yaml`](../../configs/phase7/experiment_design.yaml).

**Objective.** Separate shared adaptation (format, domain, optimisation) from language-specific cross-lingual transfer in small-budget LoRA fine-tuning of Qwen3-4B on EN/HI/BN, and test whether representation geometry is associated with the language-specific part.

PCGrad is **not** the focus. Phase 6 found its effect to be consistent but ≈0.05% of BPB.

## 1. Evidence that motivates the design

| # | Observation | Source |
|---|---|---|
| 1 | Every Phase 5 condition improved every evaluation language (gain over base ≥ 0.07 BPB) | `reports/phase5/transfer_matrix.json` |
| 2 | HI-only and BN-only training improved EN by ≈0.149 BPB, about 75% of EN-only's own EN gain | same |
| 3 | At matched per-language exposure (~66.7k tokens), multilingual beats monolingual, i.e. positive transfer; confounded by the learning-rate schedule | same; `reports/phase5/transfer_analysis.md` |
| 4 | PCGrad: +0.0003–0.0005 BPB, 9/9 cells | `reports/phase6/PHASE6_RESULTS.md` |
| 5 | EN–HI and EN–BN gradient conflict sits mostly in layer-0 `v_proj`; HI–BN gradients are aligned | `results/phase6/gradients/` |
| 6 | Base-model CKA: HI–BN (0.65 mean over layers) > EN–HI (0.45) ≈ EN–BN (0.43). Without the three outlier hidden dimensions: 0.67 > 0.63 > 0.59, i.e. most of the gap comes from one outlier dimension in English | `results/phase4_repaired/cka/flores_dev_n997/summary.json`; `reports/phase7/cka_analysis.md` §3 |
| 7 | Adapter-level representation geometry: see `reports/phase7/cka_analysis.md` | `results/phase7/cka/` |

Observation 2 is the central puzzle. A large part of the "transfer" may be adaptation to the shared `[EOS]+sentence` format and the Samanantar domain rather than anything language-specific.

## 2. Hypotheses (all untested)

- **H1.** Shared adaptation (format, domain, optimisation) explains a substantial part of the cross-language improvement.
- **H2.** Language-specific transfer remains after adjusting for the control: `T^specific_{A→B} > 0` for some A ≠ B.
- **H3.** Representation similarity between A and B (base-model CKA, or its change during fine-tuning) is associated with `T^specific_{A→B}`.
- **H4.** That association depends on the layer band (embeddings, early, middle, late).
- **H5.** Gradient-conflict dynamics, i.e. when EN–HI/EN–BN conflict appears, relate to representation change during fine-tuning.

## 3. Conditions

| Condition | Data | Budget | Status |
|---|---|---|---|
| Base | – | – | done (Phase 5 base evaluation; Phase 4r base representations) |
| EN-only, HI-only, BN-only, Multi | Phase 5 Samanantar splits | 200k total | done for seeds 42/123/2026; ready for seeds 7/99 |
| Monolingual, schedule-matched (comparison B) | same | 66,667 | **ready** |
| Word-shuffled EN/HI/BN (diagnostic control) | `data/processed/phase7/word_shuffled` (built; manifest with hashes) | 200k | **ready** |
| Domain-matched unrelated-language control | Samanantar, a language not evaluated (e.g. Tamil or Telugu), Indic side only | 200k | **blocked**: not available locally; needs a download and a decision on the language |

**About the word-shuffled control:**
- It keeps language, script, vocabulary, sentence length and the `[EOS]+sentence` format, and destroys word order.
- It is a **diagnostic sequence-statistics control, not a pure format-only control.** It still carries lexical information about its language, and shuffled text is itself out of distribution.
- `T_{shuffledHI→EN}` therefore estimates "format + domain + HI lexical exposure without syntax", not pure shared adaptation.

**About the domain-matched control.** It is the stronger control for H1/H2. It needs ≈10k Samanantar pairs of one further language. Choosing that language is a substantive decision: script and family relatedness to HI/BN changes what the control removes. Recommended: Tamil (Dravidian, a different script from both HI and BN) as the most "unrelated" option, with Marathi as a related-script contrast if budget allows. **Not downloaded; needs your approval.**

**Training data never includes FLORES or other evaluation content.** The near-duplicate audit found no FLORES contamination: `reports/data_integrity/near_duplicate_audit.md`.

## 4. Learning-rate schedule: two distinct comparisons

- **A. Equal total token budget.** Every condition sees 200,000 predicted tokens. Multilingual sees ≈66.7k per language. This is the Phase 5 design; schedules are identical (98 planned updates).
- **B. Equal per-language exposure with a schedule matched to each run.** Monolingual runs train on 66,667 tokens with a schedule computed for that budget: `ceil(66667/2048) = 33` updates, 1 warm-up, decaying to zero. Compare them with the multilingual 200k run, which sees ≈66.7k tokens per language.

The Phase 5 mid-run checkpoints (≈66.7k tokens) **must not** be used for B: their learning rate was still at ≈2/3 of peak, with two thirds of the schedule unused. The trainer derives the schedule from `--token-budget`, so B needs no code change.

## 4a. Pilot: comparison B, EN-only, seed 42 (one run)

**Purpose.** Check the full training → evaluation path of `run_phase7_training.py --execute --evaluate` on real data, and get a first look at the schedule confound. Data and design were unambiguous and needed no new download.

**Run:**
- Unmodified Phase 5 trainer, run with `--token-budget 66667`.
- 66,667 tokens consumed; the learning rate had decayed to 5.6 × 10⁻⁵ by 50k tokens.
- Training took 2,003 s and evaluation 1,241 s. Code commit `3ef9692`.
- Outputs:
  - adapter: `results/phase7/training/schedule_matched/en/en/seed_42/final_66667_tokens` (SHA-256 `38243165…`);
  - evaluation: `results/phase7/evaluation/B/en/`;
  - comparison: `results/phase7/evaluation/B/comparison_1runs.json` (`scripts/phase7/compare_schedule_matched.py`).

**Corpus-BPB gain over base on FLORES devtest.** Brackets: paired document bootstrap, which covers the evaluation sample only.

| Adapter | EN | HI | BN |
|---|---|---|---|
| **EN-only, 66,667 tokens, schedule for 66,667 (pilot, seed 42)** | **0.1685** [0.162, 0.176] | 0.1506 | 0.1423 |
| EN-only Phase 5 mid-run, ≈66.7k tokens, schedule for 200k (seed 42 / mean of 3) | 0.1582 / 0.1575 | 0.1437 / 0.1431 | 0.1213 / 0.1230 |
| Multi final, 200k tokens, ≈66.7k per language (seed 42 / mean of 3) | 0.1819 / 0.1795 | 0.2548 / 0.2550 | 0.2159 / 0.2161 |
| EN-only final, 200k tokens (mean of 3) | 0.1978 | 0.1811 | 0.1218 |

**Paired differences** (seed 42):

| Difference | EN | HI | BN |
|---|---|---|---|
| Pilot − mid-run | +0.0103 [0.008, 0.013] | +0.0069 | +0.0210 |
| Multi − pilot | +0.0134 [0.011, 0.016] | — | — |

**Reading (one seed, so no training-level inference):**
- Matching the schedule raises EN-only's EN gain by about 0.010. That is about half of the 0.022 advantage that Multi showed over the mid-run checkpoint (`reports/phase5/transfer_analysis.md` §3.6).
- Multi still beats the schedule-matched run on EN by 0.013, and all three Multi seeds (0.177–0.182) are above the pilot.
- Whether that remainder survives seed variation needs B runs at seeds 123 and 2026 (≈1 h each including evaluation).
- **Unexpected:** the pilot transfers *more* to BN (0.142) than any final or mid-run EN-only checkpoint of the 200k runs, in any seed (0.117–0.128). This needs replication before it is interpreted.

## 5. Transfer decomposition

For evaluation language B and training condition A (corpus BPB, FLORES devtest):

```
T_{A→B}          = BPB_B(base) − BPB_B(A)                          (positive = improvement)
T^specific_{A→B} = T_{A→B} − T_{control→B}
```

- **Paired by seed** when the control has the same seeds (seed s of A minus seed s of the control); otherwise the difference of seed means with a Welch interval.
- **Assumption:** the control reproduces every shared effect (format, domain, optimisation, schedule) and nothing specific to A.
- **Limitations:**
  - No available control satisfies the assumption exactly: word shuffling keeps lexical identity, and an unrelated language has its own transfer to B.
  - `T^specific` is an **operational, control-adjusted quantity, not a causal effect.**
  - Different controls answer different questions, so the results must be reported per control.

Implementation: `scripts/phase7/transfer_decomposition.py` (registry-driven; tested in `tests/phase7/test_phase7.py`).

## 6. Representation geometry

| Choice | Specification |
|---|---|
| Sentences | FLORES-200 dev, 997 three-way-aligned sentences (disjoint from the devtest used for BPB), 281 documents |
| Layers | all 37 hidden states (0 = embeddings, 1–36 = decoder layers, the last after the final RMSNorm); bands: embeddings (0), early (1–9), middle (10–27), late (28–36) |
| Pooling | mean over the sentence's text tokens, `[EOS]` marker excluded, FP32. Sensitivity check: `--include-marker` (base model) |
| Models | base; the final 200k adapter of each condition × seed, resolved from run metadata (`scripts/phase7/p7_common.py:resolve_adapter`), in eval mode (no dropout) |
| Alignment | identical sentence list (row, id, document) verified against the base before any comparison |
| Estimators | linear CKA with centred Gram matrices (float64 HSIC); debiased CKA (unbiased HSIC) as a point estimate |
| Comparisons | (i) cross-language CKA within each model; (ii) its change from base; (iii) base vs adapter, same language |
| Uncertainty | **seed level (primary):** mean, SD, n over training seeds. **Evaluation sample (secondary):** 1,000 FLORES-document bootstrap resamples with the *same* weights for base and adapter (paired) |
| Null | permutation of sentence correspondence (1,000 permutations, max-T FWER over layers × pairs), via `scripts/phase4_repaired/compute_cka.py` |
| Outlier-dimension sensitivity | Linear CKA can be dominated by one high-variance hidden dimension. Qwen3-4B has such channels: dimension 4 carries up to 41% of the EN variance at hidden states 17–33, almost all of it from 5 sentences. Rule, applied to the **base model only**: exclude every dimension whose variance share exceeds 5% in any language and hidden state. This gives dimensions 0, 4 and 21 (`scripts/phase7/outlier_dimensions.py` → `results/phase7/cka/outlier_dimensions/flores_dev_n997.json`). Every CKA result is reported with all dimensions (primary) and with these excluded (`compute_phase7_cka.py --exclude-dims 0,4,21`) |

Sentences and documents are never treated as independent replications of training. With 3 seeds per condition, statements about adapter-induced geometry changes are descriptive. H3/H4 tests use the seed-level `T^specific` against the CKA statistic, with only 6 directed pairs, so they are exploratory.

## 7. Statistics

- **Seed is the unit:** use ≥5 seeds for the central cells (A, B and controls), i.e. seeds 42, 123, 2026, 7 and 99.
- **Primary:** per cell, the seed mean with a t interval (n−1 df), a one-sample or paired t-test, and the effect size (Cohen's d_z). Holm correction across all cells in a table (9 cells per matrix).
- **Secondary:** a FLORES-document bootstrap per trained model (evaluation-sample uncertainty only).
- **Sensitivity:** corpus vs mean per-sentence BPB; pooling with or without the EOS marker; CKA with the base-model outlier dimensions excluded; leave-one-seed-out.
- **Never** treat the 1,012 test sentences as 1,012 independent training runs.

## 8. Cost (Apple M4, 16 GB; from Phase 5/6 wall-clock times)

| Block | Runs | Training | Evaluation (0.3 h each) | Storage |
|---|---:|---:|---:|---:|
| A, 2 new seeds × 4 conditions | 8 | ≈13 h | ≈2.4 h | ≈0.2 GB adapters |
| B, 3 languages × 5 seeds | 15 | ≈8 h | ≈4.5 h | ≈0.3 GB |
| Word-shuffled controls, 3 × 5 seeds | 15 | ≈24 h | ≈4.5 h | ≈0.3 GB |
| Domain-matched control, 1 × 5 seeds (if approved) | 5 | ≈8 h | ≈1.5 h | ≈0.1 GB |
| Representations, 20 extra adapters | 20 | – | ≈6.4 h | ≈23 GB (1.13 GB each) |

The total is about 3–4 days of sequential compute on the M4. The GPU runs one job at a time.

## 9. Infrastructure (implemented and tested)

| Component | File |
|---|---|
| Design config | `configs/phase7/experiment_design.yaml`, `configs/phase7/representations.yaml` |
| Adapter resolution by metadata | `scripts/phase7/p7_common.py` |
| Control data builder | `scripts/phase7/build_control_data.py` |
| Training plan and launcher (dry run by default; `--execute` to train) | `scripts/phase7/run_phase7_training.py`. Uses the unmodified Phase 5 trainer |
| Comparison-B analysis | `scripts/phase7/compare_schedule_matched.py` |
| Evaluation | `scripts/phase5/evaluate_transfer.py` (records provenance; refuses to overwrite) |
| Representations | `scripts/phase7/extract_adapter_representations.py` → `scripts/phase4_repaired/extract_representations.py --adapter-dir` |
| CKA analysis | `scripts/phase7/compute_phase7_cka.py` (`--exclude-dims` for the outlier-dimension sensitivity analysis) |
| Outlier-dimension rule (base model only) | `scripts/phase7/outlier_dimensions.py` |
| Decomposition and statistics | `scripts/phase7/transfer_decomposition.py`, `scripts/phase7/p7_stats.py` |
| Validation | `p7_stats.validate_eval_rows` (count, order, finite values, bytes); alignment checks in the CKA script |
| Plots | `cka_change_by_layer.png`, `transfer_total_heatmap.png` |
| Tests | `tests/phase7/test_phase7.py` (synthetic only) |

## 10. Decisions needed from you before long runs

1. **Domain-matched control:** approve downloading one Samanantar language (recommended: Tamil), or decide to rely on the word-shuffled diagnostic control alone.
2. **Seed count:** confirm 5 seeds (adds ≈2 days of compute) or keep 3 for a first pass.
3. **Run order (recommended):** B first (schedule-matched, ≈12 h with evaluation; resolves the Phase 5 confound), then the controls, then the extra seeds. B EN-only seed 42 is already done (pilot, §4a). The pilot took 0.56 h of training, against the 0.53 h estimate, plus 0.34 h of evaluation. The next runs are B EN-only seeds 123 and 2026, then B HI-only and BN-only.

Example commands (dry run by default):

```bash
venv/bin/python -B scripts/phase7/run_phase7_training.py --comparison B --condition hi --seed 42
venv/bin/python -B scripts/phase7/run_phase7_training.py --comparison control --condition shuffled_hi --seed 42
```

Add `--execute --evaluate` to train and then evaluate.
