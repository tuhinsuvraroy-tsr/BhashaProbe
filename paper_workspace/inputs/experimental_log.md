# Experimental Log

> **Status (2026-12-13): out of date.** Written on 2026-12-07, before the final programme (Phase 7, Experiments A–E). Several statements here are superseded, most importantly the matched-exposure comparison: with the learning-rate schedule matched, multilingual training is slightly *worse* than monolingual training. Use `docs/RESULTS.md`, `docs/LIMITATIONS.md` and `reports/final_research_dossier/FINAL_RESEARCH_DOSSIER.md` as the current record.

## 1. Experimental Setup
* **Model:** Qwen3-4B, Hugging Face revision 1cfa9a7208912126459214e8b04321603b3df60c, fp16 on Apple MPS (M4, 16 GB); LoRA adapters kept in fp32.
* **Fine-tuning:** LoRA rank 8, alpha 16, dropout 0.05, on q_proj and v_proj of all 36 layers (2,949,120 trainable values); AdamW, learning rate 2e-4, weight decay 0.01, gradient clipping 1.0; linear warm-up then linear decay; 2,048 predicted tokens per optimiser update; causal language modelling on "[EOS] + sentence" with every sentence token scored and no terminal EOS; maximum length 512.
* **Training data:** Samanantar sentences (English side of the en-hi and en-bn pairs; Hindi and Bengali sides), 15,929 EN, 7,986 HI and 8,009 BN training sentences; exact overlap with evaluation data removed; a near-duplicate audit found no match with FLORES-200.
* **Conditions:** EN-only, HI-only, BN-only and multilingual (EN+HI+BN, equal exposure), each with a total budget of 200,000 predicted tokens; seeds 42, 123 and 2026.
* **Evaluation:** FLORES-200 devtest, 1,012 sentences per language; corpus bits per byte (BPB) = total NLL / (ln 2 × total UTF-8 bytes); improvement = BPB(base) − BPB(adapter), positive = better. BPB is compared only within a language.
* **Gradient analysis:** per-language LoRA gradients at the trained multilingual seed-42 adapter, three disjoint 8,192-token subsets per language from the validation split, eval mode.
* **PCGrad experiment:** multilingual training in which, at every update, three per-language gradients were computed at the same weights; the PCGrad arm projected conflicting components before token-weighted aggregation, the control arm did not; control and PCGrad shared initial weights, data order and dropout randomness for each seed.
* **Representation analysis:** mean-pooled (text tokens, FP32) hidden states of 997 three-way aligned FLORES-200 dev sentences at all 37 hidden states; linear CKA with 1,000 FLORES-document bootstrap resamples and a 1,000-permutation null.
* **Uncertainty:** training seed is the unit of replication (mean ± SD over seeds); document bootstrap intervals describe evaluation-sample uncertainty only.

## 2. Raw Numeric Data

### Corpus BPB improvement over the base model after 200,000-token fine-tuning (mean ± SD over 3 seeds)

| Training condition | EN | HI | BN |
|---|---|---|---|
| Base model BPB | 1.2156 | 0.8906 | 0.8689 |
| EN-only | 0.1978 ± 0.0011 | 0.1811 ± 0.0013 | 0.1218 ± 0.0057 |
| HI-only | 0.1493 ± 0.0023 | 0.2667 ± 0.0009 | 0.0824 ± 0.0149 |
| BN-only | 0.1490 ± 0.0003 | 0.1560 ± 0.0130 | 0.2260 ± 0.0005 |
| Multilingual | 0.1795 ± 0.0024 | 0.2550 ± 0.0002 | 0.2161 ± 0.0003 |

Source: `reports/phase5/transfer_matrix.json` (cells with status valid or corrected; the EN-only seed-42 evaluation of the 20,005-token pilot adapter is excluded and replaced by the corrected evaluation)

### Corpus BPB improvement over the base model at about 66,700 tokens (Phase 5 mid-run checkpoints, one third through a 200,000-token learning-rate schedule)

| Training condition | EN | HI | BN |
|---|---|---|---|
| EN-only (mid-run) | 0.1575 ± 0.0011 | 0.1431 ± 0.0030 | 0.1230 ± 0.0014 |
| HI-only (mid-run) | 0.1385 ± 0.0005 | 0.2482 ± 0.0005 | 0.1131 ± 0.0067 |
| BN-only (mid-run) | 0.1377 ± 0.0003 | 0.1765 ± 0.0022 | 0.2109 ± 0.0011 |

Source: `reports/phase5/transfer_matrix.json`

### Cosine similarity between per-language gradients at the trained multilingual adapter (mean over 3 subsets, range in brackets)

| Parameter scope | EN–HI | EN–BN | HI–BN |
|---|---|---|---|
| All LoRA parameters | -0.512 [-0.576, -0.474] | -0.444 [-0.492, -0.415] | +0.441 [+0.402, +0.481] |
| q_proj | +0.030 [+0.010, +0.067] | -0.003 [-0.034, +0.014] | +0.063 [+0.034, +0.089] |
| v_proj | -0.535 [-0.596, -0.499] | -0.467 [-0.516, -0.436] | +0.471 [+0.433, +0.510] |
| LoRA A matrices | -0.684 [-0.760, -0.644] | -0.641 [-0.727, -0.585] | +0.641 [+0.530, +0.722] |
| LoRA B matrices | -0.499 [-0.557, -0.463] | -0.441 [-0.486, -0.416] | +0.434 [+0.398, +0.475] |

### Cosine similarity between two subsets of the same language (all parameters, mean of 3 subset pairs)

| Language | Cosine |
|---|---|
| EN | +0.810 |
| HI | +0.632 |
| BN | +0.591 |

Source: `results/phase6/gradients/gradient_metrics.csv`, `results/phase6/gradients/layerwise_gradient_metrics.csv`

### PCGrad versus control: corpus BPB on FLORES-200 devtest

| Method | Seed | EN | HI | BN |
|---|---|---|---|---|
| Control | 42 | 1.033551 | 0.635840 | 0.652969 |
| Control | 123 | 1.036006 | 0.635654 | 0.653105 |
| Control | 2026 | 1.038169 | 0.635719 | 0.652603 |
| Pcgrad | 42 | 1.032881 | 0.635534 | 0.652601 |
| Pcgrad | 123 | 1.035668 | 0.635265 | 0.652808 |
| Pcgrad | 2026 | 1.037712 | 0.635261 | 0.652352 |

Source: `results/phase6/pcgrad/evaluation/<method>_seed<seed>/summary.json` (collected in `reports/phase6/PHASE6_RUN_MANIFEST.json`)

### PCGrad minus control: corpus BPB difference (control − PCGrad; positive = PCGrad better)

| Language | Seed 42 | Seed 123 | Seed 2026 | Mean ± SD |
|---|---|---|---|---|
| EN | +0.00067 | +0.00034 | +0.00046 | +0.00049 ± 0.00017 |
| HI | +0.00031 | +0.00039 | +0.00046 | +0.00038 ± 0.00008 |
| BN | +0.00037 | +0.00030 | +0.00025 | +0.00031 ± 0.00006 |

Source: `results/phase6/pcgrad/evaluation/comparison/comparison.json`

### Training statistics of the six multilingual runs

| Method | Seed | Optimiser updates | Total tokens | Training seconds |
|---|---|---|---|---|
| Control | 42 | 95 | 200093 | 8555 |
| Control | 123 | 96 | 200138 | 4156 |
| Control | 2026 | 96 | 200007 | 5203 |
| Pcgrad | 42 | 95 | 200093 | 5268 |
| Pcgrad | 123 | 96 | 200138 | 4132 |
| Pcgrad | 2026 | 96 | 200007 | 5484 |

Source: `reports/phase6/PHASE6_RUN_MANIFEST.json`

### Base-model cross-language CKA on FLORES-200 dev (997 sentences), mean over 37 hidden states

| Language pair | Linear CKA | Debiased CKA | Linear CKA without outlier dimensions 0, 4, 21 |
|---|---|---|---|
| EN–HI | 0.452 | 0.440 | 0.629 |
| EN–BN | 0.429 | 0.416 | 0.593 |
| HI–BN | 0.653 | 0.641 | 0.670 |

Source: `results/phase4_repaired/cka/flores_dev_n997/summary.json`; `results/phase7/cka/analysis_12runs_excl_dims_0_4_21/cross_language_cka_change.csv` (column base_cka)

### Outlier hidden dimensions in the base model (variance share above 5% in any language and hidden state)

| Dimension | Where | Maximum share of total variance | Share of that dimension's variance from its top 5 sentences |
|---|---|---|---|
| 0 | EN states 2,3,4,5,6; HI states 2,3,4,5,6,35; BN states 2,3,4,5,6,35 | 0.194 (EN, state 2) | 0.059 |
| 4 | EN states 17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33; HI states 35; BN states 35 | 0.412 (EN, state 17) | 0.989 |
| 21 | EN states 2,3 | 0.071 (EN, state 2) | 0.063 |

Source: `results/phase7/cka/outlier_dimensions/flores_dev_n997.json`

### Change in cross-language linear CKA after fine-tuning (adapter − base), all 2,560 hidden dimensions; mean over hidden states in each band, mean ± SD over seeds

| Training condition | Pair | Embeddings | Early | Middle | Late | Seeds |
|---|---|---|---|---|---|---|
| en | EN–HI | +0.0000 ± 0.0000 | -0.0116 ± 0.0001 | +0.0164 ± 0.0077 | +0.0575 ± 0.0003 | 3 |
| en | EN–BN | +0.0000 ± 0.0000 | -0.0101 ± 0.0006 | -0.0020 ± 0.0033 | +0.0354 ± 0.0017 | 3 |
| en | HI–BN | +0.0000 ± 0.0000 | -0.0055 ± 0.0005 | +0.0115 ± 0.0006 | +0.0217 ± 0.0023 | 3 |
| hi | EN–HI | +0.0000 ± 0.0000 | -0.0051 ± 0.0014 | +0.0240 ± 0.0038 | +0.0743 ± 0.0028 | 3 |
| hi | EN–BN | +0.0000 ± 0.0000 | -0.0031 ± 0.0009 | +0.0240 ± 0.0032 | +0.0160 ± 0.0034 | 3 |
| hi | HI–BN | +0.0000 ± 0.0000 | -0.0082 ± 0.0011 | +0.0215 ± 0.0017 | -0.0043 ± 0.0039 | 3 |
| bn | EN–HI | +0.0000 ± 0.0000 | -0.0076 ± 0.0007 | +0.0437 ± 0.0103 | +0.0373 ± 0.0042 | 3 |
| bn | EN–BN | +0.0000 ± 0.0000 | -0.0073 ± 0.0004 | +0.0455 ± 0.0095 | +0.0748 ± 0.0005 | 3 |
| bn | HI–BN | +0.0000 ± 0.0000 | -0.0055 ± 0.0022 | +0.0278 ± 0.0010 | +0.0214 ± 0.0044 | 3 |
| multi | EN–HI | +0.0000 ± 0.0000 | -0.0062 ± 0.0001 | +0.0310 ± 0.0300 | +0.0733 ± 0.0062 | 3 |
| multi | EN–BN | +0.0000 ± 0.0000 | -0.0059 ± 0.0002 | +0.0007 ± 0.0230 | +0.0607 ± 0.0054 | 3 |
| multi | HI–BN | +0.0000 ± 0.0000 | -0.0069 ± 0.0012 | +0.0241 ± 0.0039 | +0.0630 ± 0.0022 | 3 |

Source: `results/phase7/cka/analysis_12runs/cross_language_cka_change_by_band.csv`

### Change in cross-language linear CKA after fine-tuning (adapter − base), outlier dimensions 0, 4, 21 excluded; mean over hidden states in each band, mean ± SD over seeds

| Training condition | Pair | Embeddings | Early | Middle | Late | Seeds |
|---|---|---|---|---|---|---|
| en | EN–HI | +0.0000 ± 0.0000 | -0.0070 ± 0.0006 | +0.0013 ± 0.0005 | +0.0132 ± 0.0014 | 3 |
| en | EN–BN | +0.0000 ± 0.0000 | -0.0059 ± 0.0006 | +0.0044 ± 0.0003 | +0.0011 ± 0.0017 | 3 |
| en | HI–BN | +0.0000 ± 0.0000 | -0.0050 ± 0.0004 | +0.0122 ± 0.0002 | +0.0096 ± 0.0023 | 3 |
| hi | EN–HI | +0.0000 ± 0.0000 | -0.0015 ± 0.0012 | +0.0200 ± 0.0009 | +0.0383 ± 0.0018 | 3 |
| hi | EN–BN | +0.0000 ± 0.0000 | +0.0003 ± 0.0009 | +0.0201 ± 0.0003 | -0.0133 ± 0.0029 | 3 |
| hi | HI–BN | +0.0000 ± 0.0000 | -0.0030 ± 0.0006 | +0.0253 ± 0.0014 | -0.0231 ± 0.0045 | 3 |
| bn | EN–HI | +0.0000 ± 0.0000 | -0.0034 ± 0.0008 | +0.0229 ± 0.0005 | +0.0036 ± 0.0039 | 3 |
| bn | EN–BN | +0.0000 ± 0.0000 | -0.0035 ± 0.0006 | +0.0262 ± 0.0007 | +0.0404 ± 0.0012 | 3 |
| bn | HI–BN | +0.0000 ± 0.0000 | -0.0006 ± 0.0010 | +0.0316 ± 0.0004 | +0.0054 ± 0.0050 | 3 |
| multi | EN–HI | +0.0000 ± 0.0000 | -0.0024 ± 0.0004 | +0.0186 ± 0.0009 | +0.0330 ± 0.0027 | 3 |
| multi | EN–BN | +0.0000 ± 0.0000 | -0.0025 ± 0.0003 | +0.0178 ± 0.0008 | +0.0277 ± 0.0030 | 3 |
| multi | HI–BN | +0.0000 ± 0.0000 | -0.0030 ± 0.0006 | +0.0286 ± 0.0012 | +0.0476 ± 0.0022 | 3 |

Source: `results/phase7/cka/analysis_12runs_excl_dims_0_4_21/cross_language_cka_change_by_band.csv`

### Pilot: English-only training on 66,667 tokens with a learning-rate schedule for that budget (one seed), versus the 200,000-token multilingual adapter, which saw about 66,700 English tokens

| Adapter | Seeds | EN | HI | BN |
|---|---|---|---|---|
| EN-only, 66,667 tokens, schedule for 66,667 tokens (pilot) | 42 | 0.1685 | 0.1506 | 0.1423 |
| EN-only, Phase 5 mid-run checkpoint at about 66,700 tokens (schedule for 200,000 tokens) | 3 | 0.1575 ± 0.0011 | 0.1431 ± 0.0030 | 0.1230 ± 0.0014 |
| Multilingual, 200,000 tokens (about 66,700 per language) | 3 | 0.1795 ± 0.0024 | 0.2550 ± 0.0002 | 0.2161 ± 0.0003 |
| EN-only, 200,000 tokens | 3 | 0.1978 ± 0.0011 | 0.1811 ± 0.0013 | 0.1218 ± 0.0057 |

Values are corpus BPB improvements over the base model on FLORES-200 devtest.
Source: `results/phase7/evaluation/B/en/en_seed42_final_summary.json`, `reports/phase5/transfer_matrix.json`

## 3. Qualitative Observations
* The Phase 5 English-only seed-42 evaluation originally scored a 20,005-token pilot adapter; it was re-evaluated with the 200,039-token adapter, and the re-evaluation recorded the adapter path and SHA-256.
* Every training condition improved every evaluation language relative to the base model.
* Hindi-only and Bengali-only training improved English BPB by about three quarters as much as English-only training did.
* Hindi-only training improved Bengali by about a third as much as Bengali-only training did, and less than English-only training improved Bengali; Bengali-only training improved Hindi by about 58% as much as Hindi-only training did.
* At an equal total budget of 200,000 tokens, the multilingual adapter improved each language by 0.010–0.018 BPB less than the monolingual adapter for that language.
* Within the same monolingual runs, the improvement on the training language and on English grew between the mid-run checkpoint and the final adapter, whereas Hindi-only training's improvement on Bengali fell in all three seeds (mean −0.031 BPB) and Bengali-only training's improvement on Hindi fell in all three seeds (mean −0.021 BPB); the learning rate differed between the two time points.
* Gradient conflict between English and the two Indic languages at the trained multilingual adapter was concentrated in the layer-0 v_proj LoRA parameters, which carried 54–76% of the squared gradient norm; without layer 0 the cosines were close to zero.
* During multilingual training the English–Hindi gradient cosine was positive over the first 10 updates (about +0.42) and negative over the last 10 (about −0.09 to −0.15).
* PCGrad lowered corpus BPB in all nine seed-language combinations by 0.0003–0.0005, about 0.05% of BPB; it did not change how often the language gradients conflicted.
* The control and PCGrad runs were bit-identical until the first projection (update 19 or 22).
* Per-seed document-bootstrap intervals excluded zero even for two runs of the same algorithm that differed only in dropout masks, so they do not capture training-seed variation.
* No exact or high-similarity near-duplicates were found between training or validation data and FLORES-200.
* In the base model, one hidden dimension (4) carried up to 41% of the variance of the English sentence vectors at hidden states 17–33, and 99% of that dimension's variance came from five of the 997 sentences; linear CKA between English and the Indic languages at those states mainly reflected these five sentences.
* Excluding the three base-model outlier dimensions (0, 4, 21) raised mean linear CKA over hidden states from 0.45 to 0.63 for EN–HI and from 0.43 to 0.59 for EN–BN, and from 0.65 to 0.67 for HI–BN.
* Without the outlier dimensions, fine-tuning changed cross-language linear CKA by at most 0.048 when averaged over the early, middle or late hidden states; it fell slightly in the early states (33 of 36 seed-condition-pair cells) and rose in the middle states (36 of 36), with seed standard deviations of at most 0.005.
* Without the outlier dimensions, every adapter's representations stayed close to the base model's (linear CKA at least 0.89 when averaged over the early, middle or late states); with all dimensions, the English representations appeared to change strongly at hidden states 17–23 (CKA with the base 0.07–0.17) in every condition, which reflected the outlier dimension.
* At the final hidden state, Hindi-only training lowered Hindi–Bengali CKA by 0.30 and Bengali-only training by 0.25, and each changed the other Indic language's final-state representation most (CKA with the base model 0.49 and 0.46); multilingual training raised Hindi–Bengali CKA at that state by 0.08.
* In a single-seed pilot, English-only training on 66,667 tokens with a learning-rate schedule for that budget improved English BPB by 0.1685, which is 0.010 more than the Phase 5 English-only checkpoint at the same number of tokens (whose schedule was set for 200,000 tokens) and 0.013 less than the multilingual seed-42 adapter; it also improved Bengali by 0.142, more than any final or mid-run English-only checkpoint of the 200,000-token runs in any seed (0.117–0.128).
* Including the [EOS] marker in mean pooling raised mean cross-language CKA of the base model by 0.05–0.17, because the marker's hidden state is identical in every sentence and enters the mean with weight 1/(length + 1); the first principal component then followed 1/(length + 1) almost exactly.
