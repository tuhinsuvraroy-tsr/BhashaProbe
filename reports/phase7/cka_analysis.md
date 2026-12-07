# Phase 7 Representation Geometry (CKA) Analysis

*Written 2026-12-07 from saved artifacts. CKA is descriptive: it measures similarity of representational geometry, not whether similarity causes transfer. No hypothesis (H3/H4) is tested here; see §7.*

## 1. Inputs

| Item | Value | Source |
|---|---|---|
| Sentences | 997 three-way-aligned FLORES-200 **dev** sentences in 281 documents. These are disjoint from the devtest sentences used for BPB. | `results/phase4_repaired/representations/flores_dev_n997/sentences.jsonl` (hash in `metadata.json`) |
| Hidden states | 37: 0 = embeddings, 1–36 = decoder layers; the last is taken after the final RMSNorm | extractor metadata |
| Pooling | mean over the sentence's text tokens, `[EOS]` marker excluded; FP32 accumulation | `scripts/phase4_repaired/extract_representations.py` |
| Base model | Phase 4-repaired representations, **reused unchanged**. The SHA-256 of all four artifacts was re-checked against `metadata.json`. | `results/phase4_repaired/representations/flores_dev_n997/` |
| Adapters | final 200k-token Phase 5 adapters, EN-only, HI-only, BN-only and Multi, seeds 42, 123 and 2026 (12 runs). Each was resolved from `run_metadata.json`, loaded in eval mode (LoRA dropout off), and checked parameter by parameter against its safetensors file. Its SHA-256 is recorded and was re-verified. | `results/phase7/representations/<condition>/seed_<seed>/metadata.json` |
| Alignment | Each adapter's sentence list (row, FLORES id, document) is byte-identical to the base list and is checked before every comparison. Shape, pooling, maximum length and model revision are compared as well. | `compute_phase7_cka.py:check_alignment` |

## 2. Phase 4-repaired base CKA: verified and reused

- `results/phase4_repaired/cka/flores_dev_n997/` was produced by the user on 2026-12-07 with:
  - linear CKA on centred Gram matrices (float64);
  - 1,000 FLORES-document bootstrap resamples;
  - 1,000 permutations with a single-step max-T correction over 111 layer × pair units.
- **Verification in this task:**
  - The Phase 7 code recomputed the base cross-language CKA for all 111 units. The largest absolute difference from the Phase 4r values is **0.0**.
  - All 111 units reject the permutation null (sentence correspondence destroyed) at FWER 0.05.
  - Numerical checks on real data: self-CKA = 1, symmetry error = 0, and the centred Gram row sums are ≤ 7 × 10⁻¹³ relative to the largest entry.

| Pair | Mean linear CKA over 37 states | Debiased | Range over states |
|---|---:|---:|---|
| EN–HI | 0.452 | 0.440 | 0.127 (state 17) – 0.778 (state 16) |
| EN–BN | 0.429 | 0.416 | 0.093 (state 2) – 0.746 (state 16) |
| HI–BN | 0.653 | 0.641 | 0.184 (state 1) – 0.807 (states 15–16) |

**Paired-bootstrap contrasts per hidden state.** These are descriptive and not corrected for multiplicity.

| Contrast | Lower (CI excludes 0) | Higher | Hidden states |
|---|---:|---:|---:|
| EN–HI vs HI–BN | 32 states | 2 states | 37 |
| EN–BN vs HI–BN | 35 states | 2 states | 37 |
| EN–HI vs EN–BN | 1 state | 25 states | 37 |

**Caveat on the bootstrap intervals.** Percentile intervals from a bootstrap that duplicates rows are biased upward for CKA itself. For example, EN–HI at state 0 has a point estimate of 0.457 and an interval of [0.406, 0.556]. The paired *differences* used below share resampling weights, so most of that bias cancels; they are still evaluation-sample intervals, not training-seed intervals.

## 3. Methodological finding: one outlier hidden dimension dominates linear CKA

Linear CKA weights each direction by its variance. In the base model:
- **Dimension 4 carries 41% of the total variance of the English sentence vectors at state 17**, and 25% at state 23. For HI and BN it carries ≤ 9%.
- 99% of that dimension's variance comes from **5 of the 997 sentences**, whose values are 142–272 against a typical 13–17.
- Several of these sentences contain apostrophe contractions. That is an observation, not an established cause.
- The direction is not a sentence-length effect of mean pooling: its correlation with 1/length is −0.03.

**Consequence.** At states 17–23 the English CKA mostly measures whether the *same five sentences* are extreme in both representations. For example, removing dimension 4 alone moves base EN–HI CKA at state 17 from **0.127 to 0.781**.

**Rule (fixed before looking at adapter results; base model only).** Exclude every hidden dimension whose variance share exceeds 5% (128 × uniform) in any language and hidden state.
- Implementation: `scripts/phase7/outlier_dimensions.py` → `results/phase7/cka/outlier_dimensions/flores_dev_n997.json`.
- Result: **dimensions 0, 4 and 21**:

  | Dimension | Where it exceeds 5% | Maximum share | Variance from top-5 sentences |
  |---|---|---|---|
  | 4 | EN states 17–33; HI and BN state 35 only | 41.2% (EN, state 17) | **98.9%** (EN, state 17) |
  | 0 | states 2–6 in all languages; HI and BN state 35 | 19.4% (EN, state 2) | 6–12% |
  | 21 | EN states 2–3 | 7.1% | 6% |

  Dimension 0 is a broadly distributed high-variance channel. Dimension 4 in English is driven by a handful of sentences.
- All CKA results are reported with all 2,560 dimensions (primary, comparable with Phase 4r) **and** without these 3 (sensitivity, 2,557 dimensions): `compute_phase7_cka.py --exclude-dims 0,4,21`.

**Base-model cross-language CKA, with and without the outlier dimensions** (mean over the hidden states in each band):

| Band (states) | EN–HI all | EN–HI excl. | EN–BN all | EN–BN excl. | HI–BN all | HI–BN excl. |
|---|---:|---:|---:|---:|---:|---:|
| Embeddings (0) | 0.457 | 0.457 | 0.285 | 0.285 | 0.250 | 0.250 |
| Early (1–9) | 0.351 | 0.398 | 0.314 | 0.366 | 0.453 | 0.453 |
| Middle (10–27) | 0.474 | 0.766 | 0.455 | 0.731 | 0.772 | 0.788 |
| … of which 17–23 | 0.184 | 0.781 | 0.182 | 0.750 | 0.776 | 0.804 |
| Late (28–36) | 0.510 | 0.605 | 0.507 | 0.581 | 0.661 | 0.699 |
| All (0–36) | **0.452** | **0.629** | **0.429** | **0.593** | **0.653** | **0.670** |

The ordering HI–BN > EN–HI > EN–BN survives the exclusion, but the gap between HI–BN and EN–HI shrinks from 0.20 to 0.04 (mean over states). - In the middle band the EN–HI vs HI–BN gap falls from 0.30 to 0.02.
- At states 17–23 it falls from 0.59 to 0.02.
- In the late band it falls from 0.15 to 0.09.

**The large EN-vs-Indic gap reported for Phase 4r therefore comes mainly from the hidden states where dimension 4 dominates English.** Any use of base CKA as a predictor of transfer (H3) must report both versions.

## 4. Adapter results (12 runs: 4 conditions × 3 seeds)

**Outputs:**
- `results/phase7/cka/analysis_12runs/`: all 2,560 dimensions; primary.
- `results/phase7/cka/analysis_12runs_excl_dims_0_4_21/`: outlier dimensions excluded.
- `results/phase7/cka/within/<condition>/seed_<seed>/`: per-run permutation null and cross-layer CKA.

**Uncertainty:**
- "± SD" is the standard deviation over the 3 training seeds, which are the unit of replication.
- "[k/3]" counts seeds with a positive value.
- Per-run document-bootstrap intervals use identical resampling weights for the base and every adapter, so they are paired. They describe sentence sampling only.

### 4.1 Validity checks on real data

| Check | Result |
|---|---|
| Adapter provenance | All 12 adapters: SHA-256 re-verified, condition, seed and model revision match, ≥ 200,000 tokens consumed, eval mode, loaded weights equal to the file (`load_check` in metadata) |
| Representation integrity | 36 arrays, each 997 × 37 × 2,560, all finite; artifact hashes match the metadata; sentence lists byte-identical to the base |
| Numerical sanity, states 0/18/36 for every run | self-CKA = 1 (≥ 1 − 10⁻¹⁶), symmetry error = 0, centred Gram row sums ≤ 7 × 10⁻¹³ relative |
| Embedding layer (state 0) | adapter − base change is exactly 0 in every run. This is expected, because LoRA modifies only `q_proj`/`v_proj` |
| Permutation null (within each adapter model) | all 12 runs × 111 layer-pair units reject at FWER 0.05 (max-T); the largest null 95th percentile is 0.094 |
| Reproduction of base values | the base CKA computed inside the Phase 7 analysis equals Phase 4r exactly (§2) |

### 4.2 Cross-language CKA inside each adapter model (mean over 37 states; seed mean ± SD)

| Model | EN–HI all | EN–HI excl. | EN–BN all | EN–BN excl. | HI–BN all | HI–BN excl. |
|---|---|---|---|---|---|---|
| Base | 0.452 | 0.629 | 0.429 | 0.593 | 0.653 | 0.670 |
| EN-only | 0.472 ± 0.004 | 0.631 ± 0.001 | 0.434 ± 0.002 | 0.594 ± 0.000 | 0.663 ± 0.001 | 0.677 ± 0.001 |
| HI-only | 0.481 ± 0.002 | 0.648 ± 0.001 | 0.443 ± 0.002 | 0.600 ± 0.001 | 0.661 ± 0.002 | 0.676 ± 0.002 |
| BN-only | 0.481 ± 0.005 | 0.640 ± 0.001 | 0.467 ± 0.005 | 0.615 ± 0.001 | 0.671 ± 0.001 | 0.687 ± 0.001 |
| Multi | 0.484 ± 0.016 | 0.646 ± 0.001 | 0.442 ± 0.013 | 0.608 ± 0.001 | 0.679 ± 0.002 | 0.695 ± 0.001 |

Debiased CKA, which is a point estimate, gives the same ordering and values about 0.01–0.02 lower; see `cross_language_cka_adapter.csv`. The adapters keep the base ordering, HI–BN > EN–HI > EN–BN, in every run and in both versions.

### 4.3 Change in cross-language CKA caused by fine-tuning (adapter − base)

**Band means, outlier dimensions excluded (sensitivity; seed mean ± SD [positive seeds / 3]):**

| Condition | Pair | Early (1–9) | Middle (10–27) | Late (28–36) |
|---|---|---|---|---|
| EN-only | EN–HI | −0.0070 ± 0.0006 [0/3] | +0.0013 ± 0.0005 [3/3] | +0.0132 ± 0.0014 [3/3] |
| EN-only | EN–BN | −0.0059 ± 0.0006 [0/3] | +0.0044 ± 0.0003 [3/3] | +0.0011 ± 0.0017 [2/3] |
| EN-only | HI–BN | −0.0050 ± 0.0004 [0/3] | +0.0122 ± 0.0002 [3/3] | +0.0096 ± 0.0023 [3/3] |
| HI-only | EN–HI | −0.0015 ± 0.0012 [0/3] | +0.0200 ± 0.0009 [3/3] | +0.0383 ± 0.0018 [3/3] |
| HI-only | EN–BN | +0.0003 ± 0.0009 [2/3] | +0.0201 ± 0.0003 [3/3] | −0.0133 ± 0.0029 [0/3] |
| HI-only | HI–BN | −0.0030 ± 0.0006 [0/3] | +0.0253 ± 0.0014 [3/3] | −0.0231 ± 0.0045 [0/3] |
| BN-only | EN–HI | −0.0034 ± 0.0008 [0/3] | +0.0229 ± 0.0005 [3/3] | +0.0036 ± 0.0039 [2/3] |
| BN-only | EN–BN | −0.0035 ± 0.0006 [0/3] | +0.0262 ± 0.0007 [3/3] | +0.0404 ± 0.0012 [3/3] |
| BN-only | HI–BN | −0.0006 ± 0.0010 [1/3] | +0.0316 ± 0.0004 [3/3] | +0.0054 ± 0.0050 [3/3] |
| Multi | EN–HI | −0.0024 ± 0.0004 [0/3] | +0.0186 ± 0.0009 [3/3] | +0.0330 ± 0.0027 [3/3] |
| Multi | EN–BN | −0.0025 ± 0.0003 [0/3] | +0.0178 ± 0.0008 [3/3] | +0.0277 ± 0.0030 [3/3] |
| Multi | HI–BN | −0.0030 ± 0.0006 [0/3] | +0.0286 ± 0.0012 [3/3] | +0.0476 ± 0.0022 [3/3] |

**All 2,560 dimensions (primary):** `cross_language_cka_change_by_band.csv`.
- Same signs in the early band.
- Larger and noisier changes for EN pairs in the middle and late bands. For example, Multi EN–HI middle is +0.031 ± 0.030, and BN-only EN–BN late is +0.075 ± 0.001. This is because those bands include the dimension-4 states.

**Per-run, per-state paired bootstrap** (1,332 units = 12 runs × 37 states × 3 pairs):

| Version | CI excludes 0, increase | CI excludes 0, decrease | CI includes 0 |
|---|---:|---:|---:|
| All dimensions | 594 | 150 | 588 |
| Outliers excluded | 822 | 155 | 355 |

### 4.4 How much fine-tuning moved each language (base vs adapter, same language; outliers excluded; mean over seeds)

| Condition | Language | Early | Middle | Late | State 36 (final norm) |
|---|---|---:|---:|---:|---:|
| EN-only | EN | 0.962 | 0.943 | 0.926 | 0.893 |
| EN-only | HI | 0.983 | 0.946 | 0.939 | 0.836 |
| EN-only | BN | 0.987 | 0.951 | 0.933 | 0.771 |
| HI-only | EN | 0.982 | 0.966 | 0.962 | 0.938 |
| HI-only | HI | 0.979 | 0.953 | 0.946 | 0.848 |
| HI-only | BN | 0.986 | 0.961 | 0.894 | **0.490** |
| BN-only | EN | 0.981 | 0.969 | 0.966 | 0.943 |
| BN-only | HI | 0.985 | 0.958 | 0.901 | **0.459** |
| BN-only | BN | 0.984 | 0.958 | 0.953 | 0.889 |
| Multi | EN | 0.969 | 0.946 | 0.927 | 0.895 |
| Multi | HI | 0.980 | 0.950 | 0.943 | 0.840 |
| Multi | BN | 0.984 | 0.956 | 0.951 | 0.882 |

**With all dimensions, English looks almost completely reorganised:**
- EN base-vs-adapter CKA is 0.50–0.57 in the middle band in every condition, including HI-only and BN-only.
- At states 17–23 it is 0.07–0.17.
- In the minimum unit (Multi, seed 2026, state 17) it is 0.034.

That is the dimension-4 artifact of §3. Without the outlier dimensions, English changes no more than the other languages do.

## 5. Observations (descriptive; 3 seeds; no hypothesis test)

1. **Fine-tuning changes cross-language geometry only slightly.**
   - Without the outlier dimensions, the mean change over all 37 states is +0.001 to +0.025 per condition and pair. The largest is Multi HI–BN at +0.025 ± 0.001.
   - Fine-tuned models stay ≥ 0.89 similar to the base in the early, middle and late bands.
2. **The direction is consistent.**
   - Cross-language CKA in the early band falls slightly: condition-pair means range from −0.007 to +0.000, 11 of 12 of them are negative, and 33 of 36 seed-cells are negative.
   - Every condition *raises* it in the middle band (+0.001 to +0.032; 36 of 36 positive).
   - In 11 of the 12 middle-band cells, the seed SD is at least 10 times smaller than the change. The exception is EN-only EN–HI (+0.0013 ± 0.0005).
3. **Multi raises late-band similarity for all three pairs** (+0.028 to +0.048). It is the only condition that raises HI–BN by more than 0.01: HI-only lowers it by 0.023, BN-only raises it by 0.005 and EN-only by 0.010. Each Indic monolingual condition mainly raises the late-band similarity between its training language and EN:
   - HI-only, EN–HI: +0.038;
   - BN-only, EN–BN: +0.040.
   - EN-only changes are small, the largest being EN–HI at +0.013.
4. **The final hidden state separates the two Indic languages under monolingual Indic training:**
   - HI-only training changes the *Bengali* final-state representation the most (base-vs-adapter CKA 0.49), and BN-only changes the *Hindi* one the most (0.46).
   - HI–BN cross-language CKA at state 36 falls by 0.30 (HI-only) and 0.25 (BN-only).
   - The non-training Indic language also moves away from English there: EN–BN falls by 0.26 under HI-only, and EN–HI falls by 0.20 under BN-only. So it is that language's final-state representation that changes, not the training language's.
   - Plot: `results/phase7/cka/analysis_12runs_excl_dims_0_4_21/cka_change_by_layer.png`.
   - Under Multi it rises by 0.08.
   - The final state is the input to the output layer, so this is consistent with the transfer results: HI→BN transfer is weak and shrinks between mid-run and final (`reports/phase5/transfer_analysis.md` §3). With 3 seeds and 4 conditions, it is an observation to test, not an explanation.
5. **The pooling choice matters a lot** (§6), and so does outlier handling (§3). Any CKA-transfer association must be shown to hold under both.

## 6. Pooling sensitivity: `[EOS]` marker included (base model)

Inputs and outputs:
- Representations: `results/phase7/representations_pooling_sensitivity/base_include_marker/`, from the same extractor with `--include-marker`.
- CKA: `results/phase7/cka/pooling_sensitivity/base_include_marker/`, with the same bootstrap and permutation settings.

| Band | EN–HI excl. → incl. marker | EN–BN | HI–BN |
|---|---|---|---|
| Embeddings | 0.457 → 0.458 | 0.285 → 0.286 | 0.250 → 0.250 |
| Early (1–9) | 0.351 → 0.460 | 0.314 → 0.423 | 0.453 → 0.560 |
| Middle (10–27) | 0.474 → 0.703 | 0.455 → 0.682 | 0.772 → 0.789 |
| Late (28–36) | 0.510 → 0.618 | 0.507 → 0.610 | 0.661 → 0.739 |
| All states | 0.452 → 0.617 | 0.429 → 0.591 | 0.653 → 0.707 |

**What including the marker does:**
- The marker sits at position 0 and, under causal attention, has the same hidden state in every sentence.
- Including it adds that fixed, very large vector with weight 1/(n + 1).
- The first principal component then holds 73–99.6% of the variance and is an almost exact function of 1/(n + 1): |correlation| ≥ 0.996, checked at states 10, 17 and 30 for EN and HI.
- CKA then largely measures whether translations have correlated *token counts*.

**Consequences:**
- This is why the primary pooling excludes the marker.
- The pair ordering is unchanged at 32 of 37 states.
- All 111 units still reject the permutation null.

## 7. Limitations and what this analysis does not show

- **Training replication:** three seeds per condition. The seed SDs are small, but n = 3 does not characterise the population of training runs.
- **Bootstrap intervals** describe sentence sampling for fixed models only. Their tightness says nothing about training variability.
- **H3 and H4 are not tested here.** Relating CKA to control-adjusted transfer needs the Phase 7 controls; there are 6 directed language pairs and 3 seeds.
- **The final-state observation** (§5.4) is a correlation across 4 conditions.
- **One model, one LoRA configuration, one sentence set, mean pooling.** CKA depends on pooling (§6) and on outlier channels (§3), so conclusions must be checked under both.
- **The outlier rule is a heuristic.** The 5% threshold was fixed on the base model before looking at adapter results. Other thresholds were not explored.
- **Debiased CKA** is reported as a point estimate only, because bootstrap duplicates bias the unbiased HSIC.

## 8. Reproduction

```bash
export HF_HUB_OFFLINE=1
venv/bin/python -B scripts/phase7/extract_adapter_representations.py --seeds 42 123 2026      # ~20 min per adapter (MPS)
venv/bin/python -B scripts/phase7/outlier_dimensions.py                                       # base model only
venv/bin/python -B scripts/phase7/compute_phase7_cka.py --within                              # all dimensions + permutation nulls
venv/bin/python -B scripts/phase7/compute_phase7_cka.py --exclude-dims 0,4,21                 # sensitivity
(cd scripts/phase4_repaired && ../../venv/bin/python -B extract_representations.py --include-marker \
    --output-root ../../results/phase7/representations_pooling_sensitivity --name base_include_marker)
venv/bin/python -B scripts/phase4_repaired/compute_cka.py \
    --rep-dir results/phase7/representations_pooling_sensitivity/base_include_marker \
    --output-dir results/phase7/cka/pooling_sensitivity/base_include_marker
```

Recorded code commit for the 12-run analyses: `3ef9692`. The seed-42 within-run nulls were computed at `ed3c0e3` with identical CKA code; see each `summary.json`.
