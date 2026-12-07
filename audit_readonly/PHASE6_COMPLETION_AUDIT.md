# BhashaProbe: Phase 6 Completion, Reproducibility and Scientific Validity Audit

- **Audit date:** 2026-12-06
- **Repository state audited:** git HEAD `54802fb` ("Snapshot before Phase 5 implementation"). All Phase 4-repair, Phase 5-evaluation and Phase 6 code, configs, tests and results are untracked.
- **Mode:** read-only. No training, evaluation, installs or downloads were run, and no project file was created or modified. This report is the only file written, at the user's request after the audit.
- **Evidence sources:**
  - source code, configs, `run_metadata.json`, `update_log.jsonl`, `training_log.jsonl`, `update_plan.jsonl`;
  - adapter safetensors, loaded on CPU;
  - Phase 6A gradient `.npz` files;
  - per-sentence evaluation JSONL files;
  - the existing test suites, run with synthetic data in temporary directories.
- **Independent recalculation:** all statistics in this report were recalculated from the saved files with separate scripts outside the repository, not taken from the project's own summaries. This covers token totals, conflict and projection counts, cosines, corpus and per-sentence BPB, article-level bootstrap intervals (10,000 resamples), paired t-tests and weight-space distances.

---

## 1. Executive Summary

**The Phase 6 experiments ran correctly.**
- All six runs (control and PCGrad × seeds 42, 123, 2026) and all six evaluations finished.
- I recalculated every logged count, token total, cosine and BPB value from the raw files, and every one matched.
- Control and PCGrad runs on the same seed produced bit-identical updates until PCGrad first changed a gradient (update 19 or 22). The only difference between the two arms is the PCGrad projection.

**PCGrad helped in every case, but only slightly.**
- PCGrad had lower corpus BPB than control in all 9 seed × language combinations.
- The difference is +0.00031 to +0.00049 BPB per language, about 0.05% of BPB.
- That is 0.14–0.27% of the gain fine-tuning gives over the base model.
- PCGrad changed the direction of each update, but the language gradients in later steps conflicted just as often as without it.

**PCGrad helped consistently. Whether it helped *because* it removed conflicts is not established.**
- I re-ran the same statistical test on two runs that differ only in noise (Phase 5 multilingual vs the new control). That test also reported "significant" differences, in 7 of 9 cases.
- So the per-seed confidence intervals in `comparison.json` cover only which test sentences were sampled. They do not cover training randomness.
- The most convincing evidence is that the result points the same way across all three seeds. With only three seeds that evidence is suggestive, not conclusive.

**New critical finding in Phase 5.** The "EN-only, seed 42, final" evaluation scored the 20,005-token pilot adapter, not the 200,039-token final adapter. The EN-only row of the transfer matrix is wrong because of this. The PCGrad comparison is not affected.

**Other gaps:**
- The repaired Phase 4 scripts were never run.
- There is no Phase 6 write-up.
- None of the Phase 4-repair, Phase 6 or Phase 5-evaluation code is committed to git.

**Verdict: PHASE 6 COMPLETE WITH CAVEATS.**

---

## 2. Repository and Artifact Inventory

| Component | Expected files | Found | Status | Notes |
|---|---|---|---|---|
| Phase 4 repaired code | `scripts/phase4_repaired/` (9 modules + README) | Yes | Present | Untracked in git |
| Phase 4 repaired tests | `tests/phase4_repaired/` | 3 test files | 34/34 pass | Synthetic data only |
| **Phase 4 repaired outputs** | `results/phase4_repaired/` | **No** | **MISSING** | Never run |
| Original Phase 4 outputs | `results/phase4/` | Yes | Preserved | Still contain the known flaws |
| Phase 5 training | 12 final adapters + 9 mid-run checkpoints | Yes, plus 4 extra directories | Complete | Extras: `en/seed_42/final_20005_tokens`, `checkpoint_6684_tokens`, `hi/seed_42/final_100136_tokens`, `checkpoint_33525_tokens`. The duplicates caused the seed-42 mix-up. |
| Phase 5 evaluations | base + 12 final + 9 mid-run, 1,012 sentences each | All present, all n = 1,012 | **1 wrong adapter** | See §4 |
| Phase 6A code | `measure_gradients.py`, `gradient_conflict_lib.py`, `pcgrad.py` | Yes | Present | `pcgrad.py` hash is 181f537c…, unchanged |
| Phase 6A outputs | `results/phase6/gradients/`: 3 npz, 2 csv, summary, metadata | Yes | Hashes match | |
| Phase 6B code and config | `train_pcgrad.py`, `evaluate_pcgrad.py`, `configs/phase6/pcgrad.yaml` | Yes | Present | |
| Phase 6B runs | 6 run directories | Yes | Complete | Each has an adapter, 3 logs and metadata |
| Phase 6C evaluations | 6 evaluation directories + `comparison/` | Yes | Complete | |
| Smoke-run leftovers | — | `smoke/pcgrad/seed_42.staging-62888` (the failed run), `smoke/pcgrad/seed_42` | Leftovers | Separate from the real runs |
| Stray directory | — | `results/phase6/evaluation/` (empty) | Leftover | |
| Documentation | Phase 6 README or report | **None** | **MISSING** | `reports/phase4/` and `reports/phase6/` are empty |
| Dependencies | Lock file | `requirements-lock.txt` (untracked) | Present | Matches the versions recorded in metadata |
| Version control | Commits covering the work | Only `54802fb "Snapshot before Phase 5"` | **Gap** | All Phase 4r, 5-evaluation and 6 code is untracked |

No outputs were overwritten. Every Phase 6 artifact hash recorded in metadata matches the file on disk.

---

## 3. Phase 4 Verification

| Level | Status |
|---|---|
| Code written | Yes, in `scripts/phase4_repaired/` |
| Tests pass | Yes, 34/34 on synthetic data |
| Scripts run on the real model | **No.** `results/phase4_repaired/` does not exist. |
| Experiments complete | **No** |
| Results scientifically valid | **Cannot be assessed** |

The 12 audit items (non-zero LoRA-A gradients, parameter order, seeds, truncation, pinned revision, Phase 5 LoRA settings, objective, CKA correctness and symmetry, FP32, bootstrap and permutation tests) are written and covered by synthetic tests only. None has been checked on real data.

- **Partly covered elsewhere:** Phase 6A measured gradients at the Phase 5 configuration with all 144 LoRA tensors non-zero, including LoRA-A. That covers the gradient side for the Phase 5 setup.
- **Not covered anywhere:** representation geometry (CKA), which is half of the central research question. In addition, `extract_representations.py` has no option to load an adapter, so it can only measure the base model.

---

## 4. Phase 5 Verification

**Training.**
- All 12 runs reached about 200k tokens: 200,006–200,488.
- All 12 final adapters and 9 mid-run checkpoints contain 144 tensors each, all finite, none all-zero.

**Evaluation coverage.**
- 12 final + 9 mid-run + base files exist.
- Every file has 1,012 sentences, in the same order as the evaluation data.
- Token counts per sentence match the base model's.
- The longest sentence is 359 predicted tokens, below the 512 limit, so nothing was truncated.

**Critical: the EN-only seed-42 "final" evaluation used the wrong adapter.**
- The first 50 per-sentence NLLs in `results/phase5/evaluation/adapters_full/en_seed42_final_en_per_example.jsonl` are **identical** to `results/phase5/pilot/adapters/en_seed42_pilot_en_per_example.jsonl` (maximum difference 0.0).
- The pilot evaluation was written at 01:14 on 2026-12-01. The 200k final adapter was only created at 04:13 that day, so the pilot result could only have come from the 20k adapter.
- The Phase 5 summaries do not record which adapter they scored. That is the root cause.
- The seed-42 EN-only **mid-run** result is very likely also wrong. Its EN gain is +0.057, against +0.158 and +0.156 for the other seeds, which fits the 6,684-token pilot checkpoint. This is inferred, not proven.

**Transfer matrix.** Corpus BPB, mean of 3 seeds, with the gain over the base model in brackets.

| Training condition | EN | HI | BN |
|---|---:|---:|---:|
| Base | 1.2156 | 0.8906 | 0.8689 |
| EN-only (as recorded, includes the wrong seed 42) | 1.0552 (+0.160 ± 0.065) | 0.7366 (+0.154) | 0.7604 (+0.109) |
| EN-only, valid seeds 123 and 2026 only | 1.0175 (+0.198) | 0.7098 (+0.181) | 0.7503 (+0.119) |
| HI-only | 1.0663 (+0.149 ± 0.002) | 0.6238 (+0.267 ± 0.001) | 0.7865 (+0.082 ± 0.015) |
| BN-only | 1.0666 (+0.149 ± 0.000) | 0.7346 (+0.156 ± 0.013) | 0.6429 (+0.226 ± 0.001) |
| Multilingual | 1.0361 (+0.180 ± 0.002) | 0.6356 (+0.255 ± 0.000) | 0.6528 (+0.216 ± 0.000) |

Per-seed gains (EN / HI / BN):

| Condition | Seed 42 | Seed 123 | Seed 2026 |
|---|---|---|---|
| EN-only final | 0.0849 / 0.1003 / 0.0883 (**pilot adapter**) | 0.1973 / 0.1796 / 0.1170 | 0.1990 / 0.1820 / 0.1202 |
| EN-only mid-run | 0.0565 / 0.0613 / 0.0524 (**likely pilot checkpoint**) | 0.1580 / 0.1399 / 0.1236 | 0.1562 / 0.1458 / 0.1240 |
| HI-only final | 0.1471 / 0.2661 / 0.0714 | 0.1518 / 0.2678 / 0.0765 | 0.1489 / 0.2664 / 0.0993 |
| HI-only mid-run | 0.1381 / 0.2483 / 0.1054 | 0.1391 / 0.2486 / 0.1160 | 0.1382 / 0.2476 / 0.1178 |
| BN-only final | 0.1494 / 0.1668 / 0.2264 | 0.1488 / 0.1595 / 0.2260 | 0.1488 / 0.1415 / 0.2255 |
| BN-only mid-run | 0.1374 / 0.1743 / 0.2105 | 0.1381 / 0.1787 / 0.2100 | 0.1376 / 0.1764 / 0.2121 |
| Multilingual final | 0.1819 / 0.2548 / 0.2159 | 0.1796 / 0.2552 / 0.2160 | 0.1770 / 0.2550 / 0.2164 |

**What the matrix shows:**
- **Large shared gain.** HI-only and BN-only training improve EN by 0.149 BPB, about 75% of what EN-only achieves. Every condition improves every language by at least 0.07. This is consistent with a large format or domain adaptation effect, which remains untested.
- **Token-matched comparison.** The mid-run monolingual checkpoints (~66.7k in-language tokens) can be compared with the multilingual run (~66.7k per language). Multilingual is better: HI +0.255 vs +0.248, BN +0.216 vs +0.211, EN +0.180 vs about +0.157. This suggests **positive** transfer, not negative transfer. It is confounded by the learning-rate schedule, because mid-run checkpoints are at one third of their schedule.
- **Remaining issue:** the Phase 5 summaries still report the mean per-sentence improvement (for example multi seed 42 EN: 0.1927) rather than the corpus improvement (0.1819).

---

## 5. Phase 6A Gradient Conflict Analysis

**Where the gradients came from.**
- The checkpoint is `results/phase5/multi/seed_42/final_200093_tokens`. Its file hash matches the one recorded, revision `1cfa9a72…`.
- LoRA settings were r 8, alpha 16, dropout 0.05, `q_proj`/`v_proj` on 36 layers, 2,949,120 values.
- The LoRA state hash was the same for all 3 subsets × 3 languages. The base weights were unchanged and no optimizer was created.

**How they were measured.**
- Same objective as Phase 5: an end-of-text token in front of each sentence, which is never scored.
- The model was in eval mode, so dropout was off. Training had dropout on.
- Every subset has exactly 8,192 predicted tokens per language. This was achieved by cutting one sentence at the budget boundary, removing 6, 37 and 43 tokens in subset 0.
- Three over-length HI sentences were excluded, not truncated.
- The three subsets share no sentences. EN has 404–482 sentences per subset, HI 90–104, BN 113–126.
- They come from the validation split, not FLORES and not training data.
- Each subset contains 22–35 EN–HI and EN–BN translation pairs. This is recorded and would bias cosines upward, if anything.
- The measurement took 79,937 s in total (about 22 h).

**Recalculated from the saved gradient files.**
- Results match the CSV files exactly.
- No NaN values, no zero tensors, and the same parameter order in every file.

| Scope | EN–HI cosine | EN–BN cosine | HI–BN cosine |
|---|---|---|---|
| All parameters | −0.512 [−0.576, −0.474], negative in 3/3 subsets | −0.444 [−0.492, −0.415], 3/3 | +0.441 [+0.402, +0.481], 0/3 |
| `q_proj` | +0.030 | −0.003 | +0.063 |
| `v_proj` | −0.535 | −0.467 | +0.471 |
| LoRA-A / LoRA-B | −0.684 / −0.499 | −0.641 / −0.441 | +0.641 / +0.434 |
| **All parameters except layer 0** (subset 0) | **−0.067** | **−0.057** | **+0.101** |

Gradient norms per subset: EN 0.557 / 0.597 / 0.683; HI 0.345 / 0.272 / 0.268; BN 0.255 / 0.291 / 0.279.

- **Comparison point:** two subsets of the same language have cosines of +0.81 (EN), +0.63 (HI) and +0.59 (BN). That shows the measurement captures real signal.
- **Gradient size:** the EN gradient is 2.1–2.2× larger than the HI or BN gradient.
- **Most of the conflict sits in one module.** The layer-0 `v_proj` accounts for 76% of the EN gradient's squared norm, 70% of HI's and 54% of BN's. Without layer 0, the conflict almost disappears.
- **Across layers:**
  - `v_proj` EN–HI has a negative mean cosine in 22 of 36 layers, negative in all 3 subsets in 17. The mean across layers is only −0.061, and the minimum is −0.738 at layer 0.
  - `v_proj` EN–BN is negative in 19 of 36 layers, 11 in all subsets, with a minimum of −0.644 at layer 0.
  - `v_proj` HI–BN is negative in 7 of 36 layers. `q_proj` is close to orthogonal for every pair.
- **Partly a consequence of convergence:** the averaged gradient has norm 0.16–0.19 while each language's gradient is 0.39–0.41. At a converged point the language gradients must largely cancel, so negative cosines are partly expected.

**Conclusion.** At the converged checkpoint, EN conflicts with HI and BN, while HI and BN agree. The variation between subsets is small. The conflict is concentrated in layer-0 `v_proj`. It comes from a single checkpoint with one training seed. During Phase 6B training it built up gradually: the average EN–HI cosine was +0.42 over the first 10 updates and between −0.09 and −0.15 over the last 10. Negative cosines alone did not justify PCGrad.

---

## 6. Phase 6B PCGrad Implementation Audit

**`scripts/phase6/pcgrad.py` follows the original PCGrad method (Yu et al.):**
- Each language gradient is projected only when its dot product with another is negative.
- Each language's gradient, as modified so far, is projected against the *original* gradients of the other languages.
- The order of the other languages is shuffled for each language, from a fixed seed.

**Differences from the original:**
- The per-update order seed is `seed × 1000003 + update`, so it is reproducible.
- Gradients are combined weighted by token count instead of a plain mean. Each language has about 700 tokens per update, so the weights are close to a third each. `pcgrad.py`'s own plain-mean output is not used.
- The projection is applied to the whole flattened LoRA vector, so layer-0 `v_proj` largely decides when a projection happens.
- One cosmetic issue: a conflict is counted even when the other gradient is too small to project against. This never happened here.

**Training checks, recalculated from `update_log.jsonl` for all 574 updates:**
- All three languages are present in every update.
- The weight-state check before and after the three gradient passes passed every time (`state_verified_unchanged` = true).
- The optimizer step counter runs 1…N without gaps, which shows exactly one step per update.
- Clipping never triggered: the combined gradient norm averaged 0.46–0.50, below the 1.0 limit.
- All values are finite and no gradients were missing.
- Conflict counts, projection counts and cosine = dot / (norm × norm) all recalculate exactly.
- After projection, 1–2 language pairs per run still had a negative dot product. This is a known property of applying PCGrad one language at a time with three languages.
- No training example was used twice. Total tokens were 200,007–200,138; each language got 66,630–66,825 tokens.
- The learning-rate schedule matches Phase 5. It is planned for 98 updates, so the final learning rate is 6–8e-6 rather than 0.

| Run | EN–HI / EN–BN / HI–BN conflicts | Projections | Average share of each language's gradient removed (max) |
|---|---|---|---|
| Control 42 (logged only) | 55 / 56 / 7 of 95 | 237 | 6.3% (36%) |
| PCGrad 42 | 56 / 55 / 7 of 95 | 236 | 6.5% (38%) |
| Control 123 (logged only) | 61 / 55 / 13 of 96 | 257 | 5.7% (29%) |
| PCGrad 123 | 62 / 54 / 13 of 96 | 258 | 5.7% (28%) |
| Control 2026 (logged only) | 61 / 59 / 7 of 96 | 252 | 5.2% |
| PCGrad 2026 | 61 / 60 / 8 of 96 | 255 | 5.3% (32%) |

---

## 7. Experiment Completion Matrix

| Method | Seed | Requested tokens | Actual tokens | Updates | Final checkpoint | Training log | Status |
|---|---|---:|---:|---:|---|---|---|
| Control | 42 | 200,000 | 200,093 | 95 | `final_200093_tokens` ✓ | ✓, 8,555 s | Complete |
| Control | 123 | 200,000 | 200,138 | 96 | `final_200138_tokens` ✓ | ✓, 4,156 s | Complete |
| Control | 2026 | 200,000 | 200,007 | 96 | `final_200007_tokens` ✓ | ✓, 5,203 s | Complete |
| PCGrad | 42 | 200,000 | 200,093 | 95 | `final_200093_tokens` ✓ | ✓, 5,268 s | Complete |
| PCGrad | 123 | 200,000 | 200,138 | 96 | `final_200138_tokens` ✓ | ✓, 4,132 s | Complete |
| PCGrad | 2026 | 200,000 | 200,007 | 96 | `final_200007_tokens` ✓ | ✓, 5,484 s | Complete |

**Checkpoint checks:**
- Each has 144 FP32 tensors in the expected shapes (A 8×2560; B 4096×8 for `q_proj`, 1024×8 for `v_proj`) across 36 layers.
- All values are finite and no tensor is all-zero.
- Each adapter file's hash matches the run metadata.
- The evaluation step loaded each adapter into the pinned base model after checking its hash. They were not reloaded in this audit.
- `adapter_config.json` stores `revision: null`, which is normal for PEFT. The revision is recorded in the run metadata instead.

---

## 8. Training Quality and Comparability

**Same in both arms, verified from metadata:**
- starting LoRA weights (hash),
- update plan (file hash),
- data, config and `pcgrad.py` hashes,
- revision, dtype (fp16 model, fp32 adapter), token budget and per-language exposure,
- LoRA, optimizer, learning-rate, schedule, warm-up, weight-decay and clipping settings,
- the 128 validation sentences per language.

**Bit-identical training before the first projection:**

| Seed | First PCGrad projection | First difference in logged gradients |
|---|---|---|
| 42 | update 19 | update 20 |
| 123 | update 22 | update 23 |
| 2026 | update 22 | update 23 |

This shows that training on MPS was deterministic, including dropout, and that the projection was the only difference.

**Remaining differences:**
- **The projection itself.** This is the intended treatment.
- **Wall-clock time.** It depends on machine load and is not a confound.

**How far apart the trained weights are,** measured as the Frobenius norm of the change in each LoRA weight matrix:

| Seed | Total change (control) | PCGrad vs control | New control vs Phase 5 multilingual |
|---|---|---|---|
| 42 | 4.143 | 0.090 | 0.684 |
| 123 | 4.199 | 0.081 | 0.568 |
| 2026 | 4.173 | 0.087 | 0.601 |

The new control and Phase 5 multilingual use the same algorithm with different dropout masks. The PCGrad change is about 7× smaller than that difference.

**Validation loss.** NLL on the 128 sentences was lower for PCGrad in all 9 final seed × language cases. Seed-42 control went from 4.751 to 3.652 for EN, 2.010 to 1.289 for HI and 1.754 to 1.197 for BN.

---

## 9. Phase 6C Evaluation Results

**Integrity:**
- Full FLORES devtest: 1,012 sentences per language, 281 articles, in the same order as the base model's evaluation, with the same per-sentence token counts.
- No sentence was truncated or skipped.
- The Phase 5 scoring code is unchanged (hash `fd0c612a…`).
- Total NLL, mean NLL per token, perplexity, corpus BPB and per-sentence BPB all recalculate exactly.

| Method | Seed | EN BPB | HI BPB | BN BPB |
|---|---|---:|---:|---:|
| Control | 42 | 1.033551 | 0.635840 | 0.652969 |
| Control | 123 | 1.036006 | 0.635654 | 0.653105 |
| Control | 2026 | 1.038169 | 0.635719 | 0.652603 |
| PCGrad | 42 | 1.032881 | 0.635534 | 0.652601 |
| PCGrad | 123 | 1.035668 | 0.635265 | 0.652808 |
| PCGrad | 2026 | 1.037712 | 0.635261 | 0.652352 |

**Improvement over base,** mean ± SD across seeds:

| Method | EN | HI | BN |
|---|---|---|---|
| Control | 0.17966 ± 0.00231 | 0.25483 ± 0.00009 | 0.21602 ± 0.00026 |
| PCGrad | 0.18015 ± 0.00242 | 0.25522 ± 0.00016 | 0.21632 ± 0.00023 |

**PCGrad versus control.** Δ is control BPB minus PCGrad BPB, so a positive value means PCGrad is better.

| Language | Δ per seed (42, 123, 2026) | Mean ± SD | Paired t (df = 2) | Sentences where PCGrad is better |
|---|---|---|---|---|
| EN | +0.00067, +0.00034, +0.00046 | +0.00049 ± 0.00017 | t = 5.04, p = 0.037 | 67–81% |
| HI | +0.00031, +0.00039, +0.00046 | +0.00038 ± 0.00008 | t = 8.75, p = 0.013 | 74–84% |
| BN | +0.00037, +0.00030, +0.00025 | +0.00031 ± 0.00006 | t = 8.91, p = 0.012 | 71–77% |

Per-seed corpus Δ with 95% article-bootstrap intervals (this audit's recalculation):

| Language | Seed 42 | Seed 123 | Seed 2026 |
|---|---|---|---|
| EN | +0.000670 [+0.000614, +0.000727] | +0.000338 [+0.000284, +0.000395] | +0.000458 [+0.000394, +0.000522] |
| HI | +0.000306 [+0.000276, +0.000338] | +0.000389 [+0.000358, +0.000421] | +0.000458 [+0.000427, +0.000490] |
| BN | +0.000368 [+0.000337, +0.000399] | +0.000297 [+0.000270, +0.000325] | +0.000250 [+0.000221, +0.000280] |

- In each seed, the 95% interval from resampling whole articles excludes zero.
- My own article-level bootstrap (10,000 resamples) reproduces the intervals in `comparison.json`.
- The mean per-sentence Δ is reported separately; it is 5–10% larger than the corpus Δ.
- No pilot results were mixed into these numbers.

---

## 10. PCGrad Effectiveness

1. **Did PCGrad reduce conflicts?** In the updates it applied, yes: 236–258 projections per run. In the gradients of later steps, no. The share of updates with EN–HI conflict was 59–65% with PCGrad and 58–64% with control.
2. **Did it improve overall multilingual performance?** Yes, in all three languages, by 0.0003–0.0005 BPB. That is 0.05% of BPB and about 3% of the gap between multilingual and full 200k monolingual training.
3. **Which language benefited most?** EN in absolute terms (+0.00049). In relative terms the three languages are similar.
4. **Did any language get worse?** No, in 0 of 9 cases.
5. **Did it take longer?**
   - There is no consistent difference: the paired times were 5,268 vs 8,555 s, 4,132 vs 4,156 s and 5,484 vs 5,203 s.
   - The control also computes the projection for logging, so this design cannot measure the extra cost.
6. **Did it use more memory?** Cannot be checked, because peak memory was not recorded. The extra storage is three vectors of 2.9M floats, about 35 MB.
7. **Was it consistent across seeds?** The direction was the same in 3 of 3 seeds for each language.
8. **Is the effect larger than the variation between seeds?**
   - EN: no. The effect is 0.00049 against a seed SD of 0.0023.
   - HI: yes. The effect is 0.00038 against 0.00010.
   - BN: about the same. The effect is 0.00031 against 0.00026.
   - The paired design removes most of the seed variation, which is why the paired tests above can still detect the effect.
9. **Does this support "gradient conflict caused negative transfer"?** **No.**
   - The token-matched Phase 5 comparisons show positive transfer.
   - The gap between multilingual and full monolingual training is consistent with each language simply getting fewer tokens.
   - Removing the conflicts recovered about 3% of that gap.
10. **Could the training implementation explain the result?** Implementation differences between the arms are ruled out, since they were bit-identical before the first projection.
    - However, another systematic change of the same small size might produce gains of this size too. For example, PCGrad effectively increases the weight of the partner language's gradient during conflicts.
    - No matched-perturbation control was run to rule this out.

**Status of each claim:**

| Type | Claim |
|---|---|
| Verified fact | The two arms are identical except for the projection, and the counts and BPB values recalculate exactly. |
| Numerical observation | PCGrad had lower BPB in 9 of 9 cases. |
| Statistical evidence | Paired t-tests with 3 seeds and the sign pattern. This is suggestive, not conclusive. |
| Interpretation | There is a real but practically negligible improvement. |
| Hypothesis, untested | The gain comes from removing conflicts rather than from reweighting. |

---

## 11. Statistical and Scientific Validity

- **What the article-bootstrap intervals measure:** only which test sentences were sampled. To check this, I ran the same analysis on two runs that differ only in noise: Phase 5 multilingual against the new control.
  - Their differences were EN +0.00015, HI −0.00018 and BN −0.00007, in mixed directions, with magnitudes up to 0.00035.
  - Their per-seed intervals **also excluded zero in 7 of 9 cases.**
  - So the per-seed "significance" in `comparison.json` says nothing about the method. The seed is the correct unit of analysis.

  | Language | Seed 42 | Seed 123 | Seed 2026 | Seeds positive |
  |---|---|---|---|---|
  | EN | +0.000119 [+0.000054, +0.000181] | −0.000016 [−0.000095, +0.000063] | +0.000353 [+0.000247, +0.000455] | 2 of 3 |
  | HI | −0.000116 [−0.000149, −0.000083] | −0.000311 [−0.000350, −0.000272] | −0.000108 [−0.000141, −0.000075] | 0 of 3 |
  | BN | +0.000031 [−0.000004, +0.000065] | −0.000163 [−0.000199, −0.000129] | −0.000080 [−0.000115, −0.000044] | 1 of 3 |

  The values are Phase 5 multilingual BPB minus new-control BPB.

- **Same direction across seeds is weaker evidence than it looks.** In that noise-only comparison, HI came out the same way in all 3 seeds. With three seeds, a consistent sign happens by chance with probability ¼.
- **The paired t-tests are fragile.** They have 2 degrees of freedom and were chosen after seeing the data. With a correction for testing three languages, all p-values are ≤ 0.037.
- **In PCGrad's favour:** its change to the weights was about 7× smaller than the noise-only difference, yet it gave BPB differences at least as large and always in the same direction. That suggests a systematic effect, though a tiny one.

---

## 12. Reproducibility Assessment

**Recorded in every run's metadata:**
- Python, torch, transformers, PEFT and numpy versions (safetensors and scipy only in the lock file),
- model revision, data file hashes, seed, full config, optimizer and schedule settings, token budget and per-language exposure,
- number of updates, training duration, evaluation settings and adapter hashes and paths,
- hashes of `pcgrad.py` and the Phase 5 scoring code.

**Missing:**
1. **The recorded git commit is `54802fb`, which contains none of the code that produced these results.** All of it is untracked. Only `pcgrad.py` has its hash recorded; `train_pcgrad.py`, `evaluate_pcgrad.py` and `measure_gradients.py` do not. The "uncommitted" flag only checks `scripts/phase4_repaired`.
2. Peak memory is not recorded.
3. There is no Phase 6 README or results document.

**Could someone else reproduce this?** From this exact working folder, yes, and probably bit-for-bit on the same software. From a clone of the repository, no, because the code isn't in it.

### Tests

| Suite | Result |
|---|---|
| `tests/test_pcgrad_training.py` | 19/19 pass |
| `tests/phase6/test_measure_gradients.py` | 20/20 pass when run from `tests/phase6/`. Fails to import `_helpers` when run from the project root. |
| `tests/phase4_repaired/` | 34/34 pass |
| `tests/test_cka.py`, `tests/test_phase4_numerics.py` (original Phase 4 code) | 13 run, **5 fail**: the original `src/analysis/compute_cka.py` lacks the input checks the tests expect. These failures predate Phase 6. |

**What the tests don't cover:**
- `evaluate_pcgrad.py` (comparison, bootstrap) has no tests.
- MPS determinism isn't tested; this audit confirmed it from the run logs instead.
- All tests use synthetic data, so passing them doesn't show that the experiments are correct.

**Other code findings:**
- `scripts/phase5/evaluate_transfer.py` doesn't record the adapter path or hash, and it overwrites its output files.
- It pairs sentences with `zip(rows, scored)`, which would misalign them if any sentence were skipped. That didn't happen here: every file has n = 1,012.

---

## 13. Outstanding Issues

| Phase | Previous issue | Current status | Evidence | Required action | Affects PCGrad conclusion? |
|---|---|---|---|---|---|
| 5 | Full adapter evaluation missing | **Done, but 1 of 12 used the wrong adapter** | EN seed-42 NLLs identical to the pilot | Re-evaluate EN seed 42 into a new directory | No |
| 5 | Summaries don't record which adapter was scored | **Open, and the root cause above** | No adapter path in summaries | Record path and hash | No |
| 5 | No control for format adaptation | Open | Every condition improves EN by ≥ 0.149 | Needed for transfer claims | No (it affects the transfer interpretation) |
| 5 | Learning-rate schedule confounds token-matched comparisons | Open | Mid-run checkpoints are at ⅓ of their schedule | Needed for claims about the size of transfer | No |
| 5 | Cross-seed analysis | Partly done | `summarize_transfer.py` prints to screen; it does use corpus BPB | Save the matrix to a file | No |
| 5 | Improvement metric is the per-sentence mean | Open in Phase 5, fixed in Phase 6 | Multi seed 42 EN: 0.1927 per-sentence vs 0.1819 corpus | Report corpus BPB | No |
| 5 | Evaluator could misalign sentences if one is skipped (`zip(rows, scored)`) | Latent; not triggered (all n = 1,012) | `evaluate_transfer.py` | Fix before reuse | No |
| 4 | Zero LoRA-A gradients, truncation, seed mismatch, CKA crash, no statistical tests | Fixed in code, **never run** | No `results/phase4_repaired/` | Run it, at least the CKA part | No (it affects the geometry question) |
| 4 | Old Phase 4 tests | 5 of 13 fail | `tests/test_phase4_numerics.py` CKA validation | Retire, or point them at the repaired code | No |
| 6 | Phase 6A test imports only work from inside their folder | Open | Import error when run from the project root | Add the path setup | No |
| 6 | 6A uses one checkpoint and one training seed | Open | `checkpoint_training_seed: 42` | Optional replication | No |
| 1 | Environment | Lock file present (untracked); fp16 on MPS | `requirements-lock.txt` | Commit it | No |
| 2 | Data integrity and near-duplicate leakage | Exact-match checks pass; near-duplicates not checked | Earlier audit | Deferrable | No |
| 3 | XorQA and XQuAD problems | Open, not used | Earlier audit | Deferrable | No |

---

## 14. Phase 6 Completion Checklist

| Item | Status | Evidence | Action |
|---|---|---|---|
| Phase 4 repair verified | PARTIAL | 34 synthetic tests; never run on the real model | Run it |
| Phase 4 gradient experiments rerun | MISSING | No `results/phase4_repaired/` | Optional; 6A covers the Phase 5 setup |
| Phase 4 CKA experiments rerun | MISSING | Same | Required for the geometry claims |
| Phase 5 full adapter evaluations completed | PARTIAL | 21/21 files; EN seed 42 final is wrong, EN seed 42 mid-run likely wrong | Re-evaluate 2 adapters |
| Phase 5 transfer matrix generated | PARTIAL | Printed to screen only; EN row wrong | Regenerate after the fix |
| Phase 6A gradient measurement completed | COMPLETE | `results/phase6/gradients/`, 3 × 3 × 8,192 tokens | — |
| All gradient artifacts verified | COMPLETE | Hashes, finite values, no zero tensors, consistent order | — |
| Gradient similarities independently recomputed | COMPLETE | Zero difference from the CSVs | — |
| Layer-wise analysis completed | COMPLETE | 216 rows: 36 layers × 2 modules × 3 pairs, recalculated | — |
| PCGrad implementation verified mathematically | COMPLETE | Matches Yu et al.; 19 tests pass | — |
| Control training, 3 seeds | COMPLETE | §7 | — |
| PCGrad training, 3 seeds | COMPLETE | §7 | — |
| Control and PCGrad comparable | COMPLETE | Bit-identical until the first projection | — |
| All six checkpoints load | COMPLETE | Hash-checked loading during evaluation; tensors sound | — |
| All six adapters evaluated | COMPLETE | `results/phase6/pcgrad/evaluation/*` | — |
| Full FLORES devtest evaluation | COMPLETE | 1,012 × 3, no truncation | — |
| Corpus BPB comparisons | COMPLETE | `comparison.csv`, recalculated | — |
| Cross-seed statistics | COMPLETE | Descriptive in `comparison.json`; the t-tests exist only in this audit | Record the seed-level test |
| PCGrad effectiveness analysed | PARTIAL | No matched-perturbation control; nothing written up | Write it up |
| Reproducibility documented | PARTIAL | Detailed metadata; code uncommitted; no README; no peak memory | Commit the code and write a README |
| No critical issue invalidates the results | PARTIAL | The PCGrad comparison stands; the Phase 5 EN-only row doesn't | Fix the Phase 5 evaluation |

---

## 15. Phase 6 Verdict

# PHASE 6 COMPLETE WITH CAVEATS

**Implementation and execution: complete and verified.**
- The algorithm is correct and the two arms differ only by the projection.
- All runs and evaluations exist, every number recalculates, and nothing was overwritten.

**Scientific result: a consistent but negligible improvement.**
- PCGrad lowered BPB by about 0.0003–0.0005 in every seed and language.
- The evidence supports the claim that PCGrad gives a small improvement that points the same way in every case.
- It does **not** support these claims:
  - that PCGrad meaningfully improves multilingual transfer;
  - that gradient conflict caused negative transfer, because no negative transfer was shown at matched token counts;
  - that the gain comes from resolving conflicts rather than from any small, systematic change to the updates.

**Caveats:** three seeds; one 6A checkpoint; a write-up and committed code are missing; the Phase 5 EN-only row is wrong; Phase 4 representation geometry was never measured.

---

## 16. Phase 7 Readiness and Recommendation

**You can proceed to Phase 7 after the four mandatory items below.**

**Mandatory before Phase 7:**
1. **Commit the code** (`scripts/phase4_repaired`, `scripts/phase6`, `configs/phase6`, the tests, `summarize_transfer.py`, the lock file) so the recorded commit points to the code that ran.
2. **Re-evaluate Phase 5 EN-only seed 42** (final and mid-run) into new directories, then regenerate the transfer matrix.
3. **Write a Phase 6 results note** with the effect sizes and limits above.
4. **If Phase 7 involves representation geometry, run the repaired Phase 4 CKA.** Comparing fine-tuned adapters also needs a small `--adapter` option in `extract_representations.py`.

**Can be deferred:**
- a matched-perturbation PCGrad control and more seeds (needed only for a claim about why PCGrad helps),
- 6A on the seed-123 and seed-2026 checkpoints,
- fixing the old tests and the 6A test imports,
- the Phase 3 XorQA and XQuAD fixes,
- a near-duplicate leakage check.

**Research status so far:**
- **Original question: partly answered.** The gradient side is well characterised. The representation side has not been measured.
- **Strongest contributions:**
  - A carefully controlled demonstration that EN–Indic gradient conflict appears only late in training and sits mostly in layer-0 `v_proj`.
  - A precise null-to-negligible result for PCGrad in this setting.
- **Biggest open question:** how much of the cross-lingual gain is shared format or domain adaptation, which is suggested by the +0.149 EN gain from HI-only and BN-only training, and how much is language-specific transfer.
- **What limits publication quality:**
  - only three languages and three seeds,
  - FLORES-only evaluation,
  - no format control,
  - the learning-rate schedule confound,
  - fp16 on MPS,
  - geometry not measured.

Another gradient-surgery method isn't justified: PCGrad recovered about 3% of a gap that looks like token dilution.

**Recommended Phase 7.**

- **Objective:** separate shared format and domain adaptation from language-specific transfer, then test whether representation similarity predicts the language-specific part.
- **Hypotheses:**
  - H1: a format-only control adapter accounts for most of the cross-language gains in Phase 5.
  - H2: the remaining language-specific transfer from A to B follows the repaired CKA similarity between A and B.
- **Experiments:**
  1. Train format-control adapters with the same recipe and 200k tokens, × 3 seeds. Use either another language from the same corpus (this needs new data and explicit approval) or a same-format control that doesn't require new data.
  2. Evaluate them on FLORES devtest.
  3. Compute language-specific transfer as each condition's gain minus the format control's gain.
  4. Run the repaired CKA on the base model and on the Phase 5 adapters.
  5. Re-run the token-matched comparisons with schedules matched to token count.
- **Baselines:** the base model, the Phase 5 monolingual adapters, the Phase 5 multilingual adapter and the format control.
- **Data:** the existing Phase 5 Samanantar splits and FLORES. Optionally add a held-out set outside FLORES to check generality.
- **Metrics:** corpus BPB gain over base for each language, with seed-level inference (3–5 seeds) as the main test and the article bootstrap as secondary. For geometry, debiased CKA with its permutation and bootstrap tests.
- **Expected contribution:** a measured split between format adaptation and true cross-lingual transfer for small LoRA runs, and a test of whether representation geometry predicts transfer.
- **Risks:**
  - Only 6 directed language pairs, so any correlation will have little statistical power.
  - The choice of format control is imperfect.
  - Hardware time: about 1.2–2.4 h per training run and about 20 min per evaluation.

**Commands for the missing work.** These write only to new directories. `evaluate_transfer.py` overwrites existing files, so don't point it at the old directories.

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```
```bash
venv/bin/python -B scripts/phase5/evaluate_transfer.py --condition en --seed 42 --adapter-dir results/phase5/en/seed_42/final_200039_tokens --run-label en_seed42_final --base-results-dir results/phase5/evaluation/base --output-dir results/phase5/evaluation/adapters_full_corrected
```
```bash
venv/bin/python -B scripts/phase5/evaluate_transfer.py --condition en --seed 42 --adapter-dir results/phase5/en/seed_42/checkpoint_66667_tokens --run-label en_seed42_midrun --base-results-dir results/phase5/evaluation/base --output-dir results/phase5/evaluation/midrun_full_corrected
```

Repaired Phase 4 representations and CKA, on the base model (about 35 minutes):

```bash
venv/bin/python -B scripts/phase4_repaired/extract_representations.py
```
```bash
venv/bin/python -B scripts/phase4_repaired/compute_cka.py --rep-dir results/phase4_repaired/representations/flores_dev_n997
```

---

## Read-Only Integrity Check

- No project file was created, modified, renamed or deleted during the audit. A scan for files newer than the start of the audit found none, apart from this report.
- The analysis scripts ran from the session's temporary scratch folder and read project files only.
- The test suites were run with `-B` (no bytecode files), use synthetic models and write only to temporary directories.
- No training or evaluation was run, and no package, model or dataset was downloaded.
