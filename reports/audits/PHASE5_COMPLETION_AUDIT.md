# BhashaProbe: Phase 5 Completion and Experimental Audit

- **Audit date:** 2026-12-01
- **Repository state audited:** git HEAD `54802fb` ("Snapshot before Phase 5 implementation"). `data/`, `results/` and `reports/` are untracked.
- **Mode:** read-only. No training, evaluation, installs or downloads were run, and no project file was created or modified. This report is the only file written, at the user's request after the audit.
- **Evidence sources:** source code, logs, `run_metadata.json`, `adapter_config.json`, safetensors headers and weights (parsed in memory), evaluation JSON/JSONL files, and offline token counts with the pinned tokenizer.
- **Labels:**
  - **Verified**: confirmed directly from code or saved files.
  - **Inferred**: reasoned from the evidence but not directly confirmed.
  - **Hypothesis**: an explanation that needs a test.
  - **Missing**: no file exists.

**Verdict: Phase 5 is incomplete.** All 12 training runs finished, at about 200k tokens each rather than the planned 300k. But none of the fine-tuned adapters has been evaluated on the full FLORES-200 devtest, so the transfer matrix has only one row: the base model.

---

## 1. Executive Summary

**What is solid (Verified)**
- **All 12 runs completed normally.** Each of the 4 conditions × 3 seeds has a `complete` log event, a final adapter and complete metadata. Final token counts are 200,006 to 200,488.
- **Settings match the plan:** LoRA rank 8, alpha 16, dropout 0.05 on `q_proj` and `v_proj`, all 36 layers (2,949,120 trainable parameters). AdamW with learning rate 2e-4 and weight decay 0.01, 3% warmup then linear decay, maximum length 512, token-weighted gradient accumulation (2,048 tokens per update), and model revision `1cfa9a7208912126459214e8b04321603b3df60c` pinned.
- **Token budgets and language exposure are well controlled.** No run overshot its budget by more than 488 tokens. No training example was ever reused. Each multilingual run gave each language 66,630 to 66,825 tokens, within 0.3% of an equal three-way split.
- **The data is clean of exact leakage.** There is zero exact overlap between train, validation, FLORES devtest and FLORES dev in any language. The previously excluded row ("he said.") has not come back.
- **The base-model evaluation is correct.** It covers all 1,012 devtest sentences per language, nothing was skipped or truncated, and the BPB arithmetic recomputes exactly. It is also deterministic: the pilot base run and the full base run agree exactly on the first 50 sentences.

**What blocks completion**
1. **No fine-tuned adapter has been evaluated on full devtest (Missing).** `results/phase5/evaluation/` contains only `base/`.
2. **The budget is 200k tokens, not 300k, and nothing records why.** The English training pool holds only 296,118 tokens, so a 300k English-only run is impossible without reusing data. The "within-run" checkpoints sit at about 66.7k tokens (one third of 200k), not 100k.
3. **The one adapter evaluation that does exist is a pilot that raises a red flag.** An English-only adapter trained on 20k English tokens improved Hindi (+0.094 BPB) and Bengali (+0.078) *more* than English (+0.079). That suggests much of the "transfer" may be the model adapting to the input format or the sentence-level data, not to any language (Hypothesis).
4. **The two fair comparisons both have learning-rate confounds.** Mid-run checkpoints are saved while the learning rate is still high, and runs with different budgets get different learning-rate schedules. The HI seed-42 log shows this directly: at the same 100,136 tokens, the run that had finished its 100k schedule scored validation NLL 1.3191, while the 200k run passing that point mid-schedule scored 1.2892.
5. **None of the Phase 1–4 problems from the earlier audit (`reports/audits/BHASHAPROBE_CODEBASE_AUDIT.md`) have been fixed.** `src/`, `tests/`, `results/phase3` and `results/phase4` haven't changed since that audit.

---

## 2. Repository and Artifact Inventory

**Git (Verified):** one commit, `54802fb`. It tracks the code only. `.gitignore` excludes `data/processed/phase5/`, `results/phase5/` and `venv/`, so none of the Phase 5 data, checkpoints or logs is under version control.

**New since the previous audit:**

| Item | Path | Notes |
|---|---|---|
| Phase 5 scripts | `scripts/phase5/{prepare_phase5.py, train_lora.py, evaluate_transfer.py}` | Committed |
| Training data | `data/processed/phase5/{train,validation}/{en,hi,bn}.jsonl` | Checksums in `SHA256SUMS`; all 9 re-verified OK |
| Evaluation data | `data/processed/phase5/eval/flores_devtest/{en,hi,bn}.jsonl` | 1,012 sentences each |
| Data report | `data/processed/phase5/preparation_report.json` | |
| Runs | `results/phase5/{en,hi,bn,multi}/seed_{42,123,2026}/` | 12 logs, 25 adapter folders |
| Base evaluation | `results/phase5/evaluation/base/` | Full devtest |
| Pilot evaluations | `results/phase5/pilot/{base,adapters}/` | 50 sentences per language; EN seed-42 adapter only |

**Not present anywhere:**
- a config file for Phase 5 (every setting lives in command-line defaults)
- a Phase 5 dependency lock file
- any record of the command-line arguments used
- per-step training loss or gradient norms
- optimizer state
- any analysis or aggregation script for the transfer matrix

**Data counts** (`preparation_report.json`, Verified):

| Split | EN | HI | BN |
|---|---:|---:|---:|
| train | 15,929 | 7,986 | 8,009 |
| validation | 1,942 | 989 | 963 |
| FLORES devtest | 1,012 | 1,012 | 1,012 |

- English sentences come from the source side of both the EN-HI and EN-BN pairs, deduplicated (`prepare_phase5.py:99-106`).
- Hindi and Bengali come from the target sides.

---

## 3. Phase 1–4 Verification

| Issue from the earlier audit | Status | Evidence |
|---|---|---|
| Model revision not pinned | **Partially resolved** | Phase 5 scripts pin `1cfa9a72…` (`train_lora.py:13`, `evaluate_transfer.py:13`), and every run's metadata records it. `src/models/load_model.py`, used for Phases 3–4, still doesn't. Adapter configs store `revision: null`. |
| Environment recorded | **Partially resolved** | The venv still has torch 2.15.0, transformers 5.23.0, peft 0.22.0 (adapter configs say peft 0.22.0). The Phase 5 metadata doesn't record package versions, and there's no lock file. |
| Precision | **Unresolved** | Training and evaluation still run in FP16 on Apple MPS, while the model's native format is BF16. Adapter weights are saved in FP32. |
| Dataset integrity and leakage | **Resolved for Phase 5** | `prepare_phase5.py:129-142` removes exact overlaps between train and validation and between train and devtest; both counts are 0. My own check also found 0 overlap with FLORES dev and between validation and devtest. Only exact matches are checked, not near-duplicates. |
| `prepare_samanantar.py` could bring back the excluded row | **Unresolved** | The script is unchanged. The current Phase 5 data is clean. |
| FLORES devtest kept as an untouched test set | **Resolved** | It is used only for evaluation and doesn't overlap any training or validation text. |
| Phase 3 bugs: XorQA scored against English answers; XQuAD questions cut off by truncation; n = 20 | **Unresolved** | The files are unchanged. Phase 5 doesn't rely on them; its BPB baseline is new and correct. |
| Bits-per-byte metric | **Resolved for Phase 5** | Implemented in `evaluate_transfer.py:25-38, 84-91`. |
| Phase 4: the `lora_A` gradients are zero (gradients taken before any training step) | **Unresolved** | `src/analysis/extract_gradients.py` and the saved files are unchanged. |
| Phase 4: Hindi and Bengali sentences truncated at 96 tokens | **Unresolved** | Same |
| Phase 4: summary file is from seed 42 but the saved gradients are from seed 2026 | **Unresolved** | Same |
| Phase 4: `compute_cka.py` crashes with a `TypeError` | **Unresolved** | Same |
| Phase 4: CKA has no statistical validation | **Unresolved** | There are still no bootstrap intervals, permutation baseline or bias correction. |
| Phase 4 objective vs Phase 5 objective | **Unresolved, and the gap is now concrete** | Phase 5 trains with rank 8, alpha 16, `q_proj`/`v_proj` on all 36 layers, with an end-of-text token in front of each sentence and Samanantar data. Phase 4 measured gradients with rank 4, last layer only, at initialization, on FLORES dev. The Phase 4 gradients don't describe the Phase 5 setup. |

---

## 4. Phase 5 Experiment Completion Matrix

All runs were planned at 300k tokens and actually requested 200k. "Mid-run checkpoint" means the adapter saved at one third of the budget (about 66.7k tokens). By design the multilingual runs don't save one (`train_lora.py:231`).

| Condition | Seed | Planned | Requested | Actual tokens | Mid-run checkpoint | Final adapter | Log | Full eval | Status |
|---|---|---:|---:|---:|---|---|---|---|---|
| EN | 42 | 300k | 200k | 200,039 | `checkpoint_66667_tokens` | `final_200039_tokens` | 10 lines; pilot appended | **Missing** | Training complete; not evaluated |
| EN | 123 | 300k | 200k | 200,024 | `checkpoint_66670_tokens` | `final_200024_tokens` | 5 lines | **Missing** | Same |
| EN | 2026 | 300k | 200k | 200,007 | `checkpoint_66668_tokens` | `final_200007_tokens` | 5 lines | **Missing** | Same |
| HI | 42 | 300k | 200k | 200,006 | `checkpoint_66705_tokens` | `final_200006_tokens` | 8 lines; earlier 100k run appended | **Missing** | Same |
| HI | 123 | 300k | 200k | 200,075 | `checkpoint_66786_tokens` | `final_200075_tokens` | 5 lines | **Missing** | Same |
| HI | 2026 | 300k | 200k | 200,488 | `checkpoint_66695_tokens` | `final_200488_tokens` | 5 lines | **Missing** | Same |
| BN | 42 | 300k | 200k | 200,111 | `checkpoint_66676_tokens` | `final_200111_tokens` | 5 lines | **Missing** | Same |
| BN | 123 | 300k | 200k | 200,060 | `checkpoint_66730_tokens` | `final_200060_tokens` | 5 lines | **Missing** | Same |
| BN | 2026 | 300k | 200k | 200,046 | `checkpoint_66681_tokens` | `final_200046_tokens` | 5 lines | **Missing** | Same |
| Multi | 42 | 300k | 200k | 200,093 | none (by design) | `final_200093_tokens` | 5 lines | **Missing** | Same |
| Multi | 123 | 300k | 200k | 200,138 | none (by design) | `final_200138_tokens` | 5 lines | **Missing** | Same |
| Multi | 2026 | 300k | 200k | 200,007 | none (by design) | `final_200007_tokens` | 5 lines | **Missing** | Same |

All paths are under `results/phase5/<condition>/seed_<seed>/`.

**Extra runs that don't belong to the matrix (Verified):**
- `en/seed_42/{checkpoint_6684_tokens, final_20005_tokens}`: a 20k-token pilot with maximum length 256 (from its metadata). This is the adapter used in the pilot evaluation (Inferred from timestamps: it was the only EN adapter existing at 01:13, when the pilot ran).
- `hi/seed_42/{checkpoint_33525_tokens, final_100136_tokens}`: a separate 100k-token run.

Both wrote into the same `training_log.jsonl` as the main seed-42 run, because the log opens in append mode (`train_lora.py:183`). No run was overwritten: every folder name includes its token count.

**Run order (Verified from folder timestamps, 2026-12-01):** EN pilot 00:15–00:22; HI 100k 01:25–02:30; then seed 42 (EN, HI, BN, multi) 03:17–11:16; seed 123 11:46–16:38; seed 2026 17:08–22:45.

**Checkpoint integrity (Verified by parsing the files, not by loading them into the model):**
- All 25 adapter files have valid headers and contain 144 FP32 tensors (36 layers × 2 modules × A/B) with the expected shapes: `q_proj.lora_A` [8, 2560], `q_proj.lora_B` [4096, 8], `v_proj.lora_A` [8, 2560], `v_proj.lora_B` [1024, 8].
- The file size of 11.8 MB matches 2,949,120 FP32 values.
- No value is NaN or infinite, and the `lora_B` weights are non-zero: overall norm 2.4–2.5 for mid-run checkpoints and 2.8–3.1 for finals.
- I did not test whether the adapters load into the model.

---

## 5. Training Configuration Audit

Source: `scripts/phase5/train_lora.py` plus every `run_metadata.json`.

| Setting | Value | Where it's recorded | Same across the 12 runs? |
|---|---|---|---|
| Model / revision | `Qwen/Qwen3-4B` @ `1cfa9a72…` | metadata | Yes |
| Device / precision | MPS / float16 | metadata | Yes |
| Maximum length | 512 (the EN pilot used 256) | metadata | Yes |
| LoRA | rank 8, alpha 16, dropout 0.05, `q_proj`+`v_proj`, all layers, `bias="none"` | metadata and `adapter_config.json` | Yes |
| Optimizer | AdamW, learning rate 2e-4, weight decay 0.01 | code only (`:162`); weight decay isn't in the metadata | Inferred yes |
| Schedule | linear warmup over int(0.03 × 98) = 2 updates, then linear decay to 0 at update 98 | code only (`:164-169`) | See below |
| Accumulation | sum of per-sentence (loss × tokens), divided by accumulated tokens once ≥ 2,048 have built up | `:209-221` | Yes |
| Gradient clipping | 1.0 | code only | Yes |
| Gradient checkpointing | on | code (`:149`) | Yes |
| Sentence format | end-of-text token prepended; that token isn't scored; no end-of-text token appended | `:34-53` | Yes; matches evaluation |
| Seeds | Python, NumPy, torch and MPS seeds set; one data stream per language, seeded as `seed + i × 1009` | `:19-25, 171` | See below |
| Validation | first 128 validation sentences, every 50k tokens, **own language(s) only** | `:70-81, 223-229` | Yes |
| Duration | 3,205–9,880 s | log `elapsed_seconds` | Varies (e.g. BN seed 42 hit 3,542 s by 50k tokens versus about 820 s for other seeds; likely a machine pause; Inferred) |

**Not recorded anywhere:** number of optimizer updates, training loss, gradient norms, how many sentences were truncated in the preflight check, command-line arguments, git commit and package versions.

**Learning-rate schedule (Inferred from the logged learning rates):**
- The schedule assumes exactly 2,048 tokens per update. Each update actually runs slightly over, because it can't stop mid-sentence.
- Using `lr = 2e-4 × (98 − s)/96` to back out the number of scheduler steps *s*:
  - English runs finished at learning rate 0, meaning 98 or more steps.
  - HI, BN and multilingual runs finished at 4.2e-6 to 6.3e-6, meaning 95–96 steps, so their schedule never fully reached zero.
- The difference is small (about 2–3%) but systematic, because Hindi and Bengali sentences are longer and overshoot by more.

**Problems that affect comparisons:**
1. **The schedule depends on the budget.**
   - The mid-run checkpoint at about 66.7k tokens was saved at learning rate ≈ 1.3e-4, partway through decay. It is not the same as a model trained to completion on 66.7k tokens.
   - The multilingual final adapter, which also saw 66.7k tokens per language, was fully annealed after 3× as many updates.
   - So the "equal per-language exposure" comparison is confounded by both the learning-rate state and the number of updates.
2. **Seeding is uneven across conditions.**
   - The multilingual English stream uses the same seed as the English-only run, so multilingual English sees the *same English sentences in the same order* as English-only.
   - The multilingual Hindi and Bengali streams use `seed + 1009` and `seed + 2018`, so they see *different* sentences from the HI-only and BN-only runs.
   - This makes the multilingual-versus-monolingual comparison tighter for English than for Hindi and Bengali.
   - The LoRA starting weights are probably identical across conditions for the same seed (Inferred).
3. **Batches hold very different numbers of sentences.** One 2,048-token update is about 110 English sentences but only about 24 Hindi or 30 Bengali ones, so the gradient noise differs by condition.
4. **Code fragility.** The mid-run checkpoint forces an extra optimizer and scheduler step (`:234-239`), and logs open in append mode (`:183`).

---

## 6. Training Quality Analysis

There is **no training-loss curve**; only validation NLL every 50k tokens was logged. There's also **no step-0 (base model) validation value**, so the logs alone can't measure improvement over the base model.

Validation NLL per token, on each run's own language (first 128 Samanantar validation sentences):

| Run | 50k | 100k | 150k | 200k | Final learning rate |
|---|---|---|---|---|---|
| EN seed 42 / 123 / 2026 | 3.814 / 3.827 / 3.815 | 3.652 / 3.645 / 3.647 | 3.583 / 3.573 / 3.576 | **3.557 / 3.544 / 3.549** | 0 |
| HI seed 42 / 123 / 2026 | 1.359 / 1.356 / 1.359 | 1.289 / 1.287 / 1.289 | 1.274 / 1.273 / 1.274 | **1.270 / 1.268 / 1.270** | about 5e-6 |
| BN seed 42 / 123 / 2026 | 1.247 / 1.255 / 1.250 | 1.197 / 1.200 / 1.198 | 1.182 / 1.184 / 1.184 | **1.177 / 1.177 / 1.179** | about 5e-6 |
| Multi seed 42, EN / HI / BN | 3.926 / 1.375 / 1.253 | 3.702 / 1.306 / 1.219 | 3.669 / 1.292 / 1.201 | **3.652 / 1.289 / 1.197** | 6.3e-6 |
| Multi seed 123 | 3.950 / 1.379 / 1.256 | 3.701 / 1.306 / 1.219 | 3.676 / 1.291 / 1.201 | **3.656 / 1.288 / 1.197** | 4.2e-6 |
| Multi seed 2026 | 3.914 / 1.376 / 1.254 | 3.705 / 1.307 / 1.219 | 3.674 / 1.291 / 1.204 | **3.653 / 1.288 / 1.200** | 4.2e-6 |

Sources: `results/phase5/<condition>/seed_<seed>/training_log.jsonl`. The seed-42 EN and HI rows are taken from the main 200k run within each appended log.

**What the numbers show:**
- Every curve falls steadily and flattens after about 150k tokens. Nothing diverges or oscillates, and there's no sign of overfitting.
- Seeds barely differ: the spread across seeds at the final point is at most 0.013 NLL.
- English validation NLL stays high (about 3.55) because English validation sentences are short (18.5 tokens on average), so the hard-to-predict first word after the end-of-text token makes up a large share of the tokens (Inferred).
- The English validation sample is small: the first 128 English sentences total only 2,515 tokens, against 10,141 for Hindi and 10,819 for Bengali. The 128 are also all from the EN-HI file.

**Exploratory comparison (statistical observation only):**
- After 66.7k tokens of its own language, each language in the multilingual run reaches about the same validation NLL as the monolingual run does after 100k tokens of that language:
  - EN: 3.652–3.656 (multilingual) vs 3.645–3.652 (monolingual at 100k)
  - HI: 1.288–1.289 vs 1.287–1.289
  - BN: 1.197–1.200 vs 1.197–1.200
- This could mean positive transfer from the other two languages. It is equally consistent with:
  - the multilingual run having 3× as many updates in total,
  - its learning rate having fully decayed,
  - or a shared, language-independent "learn the data format" effect.
- These results can't tell those explanations apart.

**The 100k versus 200k runs aren't comparable:**
- Both HI seed-42 runs used the same data order and got through 100,136 tokens.
- The 100k-budget run, with its schedule finished, scored 1.3191.
- The 200k run at the same point, mid-schedule, scored 1.2892.
- That gap of about 0.03 NLL comes from the learning-rate schedule alone, which is direct evidence of the confound in §5.

No 300k run exists.

---

## 7. Token Budget and Sampling Analysis

**Available training tokens (offline count with the pinned tokenizer):**

| Language | Sentences | Training tokens | Mean tokens per sentence | Over 511 tokens | Bytes per token | Share used by a 200k run |
|---|---:|---:|---:|---:|---:|---:|
| EN | 15,929 | 296,118 | 18.6 | 0 | 4.44 | 67.5% |
| HI | 7,986 | 683,646 | 85.6 | 15 | 2.80 | 29.3% |
| BN | 8,009 | 553,641 | 69.1 | 15 | 2.52 | 36.1% |

**Findings:**
- **Requested budgets were met.** Overshoot is at most +488 tokens (HI seed 2026). Logged token counts come from the actual number of predicted tokens per sentence (`train_lora.py:210-214`), not estimates.
- **No data was reused.** Each language stream works through one shuffled pass of its data (`Stream`, lines 55-68), and no run used up its pool. The quota check (lines 133-141) would have stopped any run that tried.
- **A 300k-token English run is impossible** without reuse (296,118 tokens available). This explains the drop to 200k, but nothing records the decision.
- **Multilingual exposure per language** (EN / HI / BN tokens):
  - seed 42: 66,630 / 66,699 / 66,764
  - seed 123: 66,648 / 66,665 / 66,825
  - seed 2026: 66,638 / 66,690 / 66,679
- **The mid-run monolingual checkpoints exist at about 66.7k tokens** for all 9 monolingual runs. These match the multilingual per-language exposure. There are no 100k checkpoints inside the 200k runs; the only 100k adapter is the separate HI seed-42 run.
- **Equal tokens is not equal content.** 200k English tokens is about 10,700 sentences, while 200k Hindi tokens is about 2,300 sentences. Since BPB is measured per byte, equal token budgets also give each language different amounts of text.
- **The languages share content.** 99.7% of Hindi (7,965 / 7,986) and 99.4% of Bengali (7,962 / 8,009) training sentences are translations of sentences that are also in the English training pool (matched by `source_id`). The English-only run sees English versions of much of the Hindi and Bengali training content. Because each run samples its own subset, the overlap within any pair of runs is only partial. This doesn't leak into the test set, but it means "transfer" here includes transfer through parallel content.

---

## 8. Evaluation Integrity Audit (`scripts/phase5/evaluate_transfer.py`)

| Check | Result |
|---|---|
| Same FLORES sentences and order | **Verified** for base and pilot. Texts in the per-sentence output files match `eval/flores_devtest/*.jsonl` exactly. |
| Revision, tokenizer, dtype | Pinned revision, float16, MPS (from the summary JSONs). Verified. |
| Maximum length / truncation | 512 tokens; the longest devtest sentence is 359 tokens (EN max 79, HI 359, BN 353), so **nothing is truncated**. Verified. |
| Sentence format | End-of-text token prepended, all text tokens scored, no end token scored; same as training (`:25-38`). Verified. |
| Skipped sentences | None (n = 1,012 in each language). Verified. |
| UTF-8 byte counts | Every per-sentence byte count equals the encoded length of its text. Verified. |
| Pairing base and adapter results | Matched by position with only a count check (`:102-104`); texts are never compared. A sentence returning `None` would silently misalign `zip(rows, scored)` (`:96`). This can't happen with the current data, but the code is fragile. |
| Determinism | Pilot base and full base agree exactly on the first 50 sentences (difference 0). Verified. |
| Run identification | The pilot summary doesn't record which adapter folder it evaluated. Summary files in general don't store `--adapter-dir`. |

**Metrics (Verified against the code):**
- Total NLL = Σ (mean loss × predicted tokens). NLL per token = total NLL ÷ tokens. Perplexity = exp(NLL per token), capped at e^20.
- **Corpus BPB** = total NLL ÷ (ln 2 × total bytes). Per-sentence BPB is the same formula for one sentence. I recomputed the base numbers exactly: EN 1.215568, HI 0.890569, BN 0.868911.
- `bpb_improvement_vs_base` (`:104-105`) is the **mean of per-sentence BPB differences**. It is *not* the difference in corpus BPB, and the two measure different things:
  - Pilot EN adapter, English: corpus difference 0.0788 vs mean per-sentence difference 0.0859
  - Hindi: 0.0942 vs 0.1043
  - Bengali: 0.0777 vs 0.0892
  - Base model, mean per-sentence BPB vs corpus BPB: EN 1.254 vs 1.216; HI 0.931 vs 0.891; BN 0.906 vs 0.869
  - The per-sentence mean counts every sentence equally, so short sentences weigh more. The summary JSON only stores the per-sentence version, so only that one can be reported without recomputing.
- **Bootstrap confidence intervals** (`:40-46`) resample individual sentences (5,000 draws, percentile method), using the run's seed as the random seed. Two limits:
  1. FLORES sentences come in groups from the same article, so resampling should be done by article. The article information was dropped during data preparation (`prepare_phase5.py` keeps only `text`, `lang`, `source_file` and `source_id`).
  2. The interval covers sentence-to-sentence variation only, not seed-to-seed variation. No code combines results across seeds.
- `positive_fraction` is the share of sentences whose BPB improved.
- **Comparing BPB across languages is misleading.** Hindi and Bengali take about 2.6–2.7 UTF-8 bytes per character, versus 1.0 for English. Base BPB is EN 1.216, HI 0.891, BN 0.869, which makes Hindi and Bengali look *easier*. In bits per character (my calculation) they are clearly harder: EN 1.217, HI 2.291, BN 2.325.

---

## 9. Cross-Language Transfer Results

**Full FLORES-200 devtest (1,012 sentences per language), corpus BPB, lower is better:**

| Training condition | EN | HI | BN |
|---|---:|---:|---:|
| Base model | **1.2156** | **0.8906** | **0.8689** |
| EN-only (3 seeds) | MISSING | MISSING | MISSING |
| HI-only (3 seeds) | MISSING | MISSING | MISSING |
| BN-only (3 seeds) | MISSING | MISSING | MISSING |
| Multilingual (3 seeds) | MISSING | MISSING | MISSING |
| Mid-run monolingual checkpoints (about 66.7k tokens) | MISSING | MISSING | MISSING |

- Improvement over base, means, standard deviations and per-seed values **can't be computed** because no adapter has a full devtest result.
- Base NLL per token is EN 4.030, HI 1.708, BN 1.514; base perplexity EN 56.2, HI 5.52, BN 4.54 (`results/phase5/evaluation/base/base_summary.json`).

**Pilot only.** This is not part of the matrix and must not be combined with it: the first 50 devtest sentences, and the EN seed-42 *20k-token, maximum-length-256* pilot adapter (Inferred: `final_20005_tokens`; the summary doesn't record which adapter it used). Sources: `results/phase5/pilot/base/base_summary.json` and `results/phase5/pilot/adapters/en_seed42_pilot_summary.json`.

| Pilot | EN | HI | BN |
|---|---:|---:|---:|
| Base BPB (n = 50) | 1.2064 | 0.8780 | 0.8433 |
| EN-pilot BPB | 1.1276 | 0.7837 | 0.7655 |
| Corpus improvement | +0.079 | +0.094 | +0.078 |
| Mean per-sentence improvement [95% CI] | +0.086 [0.074, 0.099] | +0.104 [0.093, 0.116] | +0.089 [0.078, 0.101] |
| Share of sentences improved | 1.00 | 1.00 | 1.00 |

A 20k-token English-only adapter improved *every* Hindi and Bengali sentence, and by more than English.

**Hypothesis:** the adapter mostly learned the format, meaning "an end-of-text token followed by one standalone sentence". It may also have learned the sentence-level style of the data. Neither of these depends on language. Until a control rules this out, any positive transfer in the full matrix can't be read as transfer *between languages*. Possible controls:
- training on shuffled or unrelated text,
- scoring sentences with their first token excluded,
- or evaluating with a format that matches the base model's pretraining.

---

## 10. Scientific Validity Assessment

1. **Does the setup measure positive and negative transfer?** In principle yes: evaluation on all languages is paired against the base model on parallel devtest sentences. In practice, not yet. The adapter evaluations are missing, and generic format adaptation (§9) would add a shared positive shift to every cell.
2. **Are monolingual and multilingual comparisons fair?** The comparison at equal *total* tokens (200k) is fair. The comparison at equal *per-language* exposure (mid-run checkpoint vs multilingual final) is confounded by learning-rate state, update count (about 33 vs about 98) and the uneven seeding described in §5.
3. **Are token budgets and exposure controlled?** Yes for counts (§7). No for content: sentence counts differ 4.6× and bytes per token differ across languages.
4. **Do learning-rate schedules confound results?** Yes, between budgets and between the mid-run checkpoint and the final adapter (shown in §6). The small leftover learning rate in Hindi and Bengali runs is minor.
5. **Are 3 seeds enough?** For the validation curves, seed spread is tiny (≤ 0.013 NLL). It's acceptable for a first study if effects are large, but report the seed spread along with sentence-level intervals. Seeds vary only initialization and data order, not which data subset is used.
6. **Is FLORES devtest enough?** For language-model transfer at sentence level, yes as a first test (1,012 parallel sentences, about 28k English tokens). It is out of domain compared with Samanantar and has no document context. One test set isn't enough for broad claims.
7. **Is BPB comparable across languages?** **No** (§8). Compare only the *change* within each language. Never rank languages by absolute BPB, and never conclude that "multilingual helps Hindi" because Hindi's BPB is lower than English's.
8. **Is the test set independent?** Yes for exact matches (zero overlaps found). Near-duplicates weren't checked. The training data shares content across languages (§7).
9. **Could the tokenizer or script explain language differences?** Yes. Fertility is 4.4–4.8 bytes per token for English and 2.5–2.8 for Hindi and Bengali, and English sentences are short, so the first-token effect weighs more. Both shape NLL and the training dynamics.
10. **Can transfer claims be made now?** **No.** No adapter results exist.
11. **What is supported now?**
    - Training ran as specified, budgets were met, and validation NLL improved steadily on the training-domain data.
    - The base-model BPB numbers.
    - That one 20k-token English adapter lowered BPB in all three languages on 50 sentences.
12. **What would be premature?**
    - Any statement that one language helps or hurts another.
    - That multilingual training helps.
    - Any link between Phase 4 gradients or CKA and transfer.
    - Any claim based on comparing languages' absolute BPB.

**Unresolved:**
- whether the adapters load and reproduce their validation NLL
- how much of the improvement is format adaptation
- devtest results for every adapter

---

## 11. Outstanding Issues (ranked)

**Critical**
- Full devtest evaluation is missing for all 12 final adapters and all 9 mid-run checkpoints.
- No control for format or domain adaptation.
- The per-language exposure comparison is confounded by the learning-rate schedule.

**High**
- The budget changed from 300k to 200k with no written record of the decision.
- No training loss and no step-0 validation value were logged; validation covers the run's own language(s) only.
- Logs are appended into one file (pilot and 100k runs mixed into seed-42 logs).
- The improvement metric uses the per-sentence mean rather than corpus BPB.
- The bootstrap ignores both article grouping and seed variance.
- Phase 4 problems are all unresolved.

**Medium**
- Metadata lacks weight decay, schedule, update count, truncation statistics, package versions, git commit and data hashes; there's no config file.
- Uneven data-order seeding across conditions.
- Adapter configs store `revision: null`.
- FP16 instead of BF16.
- Base/adapter pairing matches by position only.
- English validation set is small (2.5k tokens).

**Low**
- Results aren't tracked in git.
- Phase 3 problems (XorQA, XQuAD) are unresolved but not used by Phase 5.

---

## 12. Phase 5 Completion Verdict

# PHASE 5 INCOMPLETE

Training is complete and well controlled for token counts. But Phase 5's purpose is a **cross-language transfer matrix**, and not a single fine-tuned adapter has been evaluated on the full test set. The only adapter evaluation (a 50-sentence pilot of a 20k-token English adapter) also points to a language-independent improvement that the current design can't separate from real transfer.

### Phase 5 completion checklist

| Item | Status | Evidence / required action |
|---|---|---|
| Environment and model reproducibility | PARTIAL | Revision pinned in Phase 5 scripts and metadata; no lock file or package versions in metadata; FP16 on MPS. *Add a lock file and versions to metadata.* |
| Dataset integrity | COMPLETE | `data/processed/phase5/SHA256SUMS` re-verified; zero exact overlap (my check plus `preparation_report.json`). |
| Training data preflight | PARTIAL | Preflight printed to console only (`train_lora.py:124`); my counts in §7. *Save preflight output; document the 200k decision.* |
| All 12 experiments completed | COMPLETE | 12 `complete` events; 200,006–200,488 tokens. |
| Checkpoints saved and loadable | PARTIAL | 25 well-formed, finite adapter files; **loading not tested**. |
| Training logs complete | PARTIAL | Validation only; no training loss, step-0 value or update count; appended logs. |
| Validation results available | PARTIAL | Own language only, 4 points per run, first 128 sentences. |
| Token budgets verified | COMPLETE | §7. |
| Language exposure verified | COMPLETE | Multilingual 66.6–66.8k per language; no reuse. |
| Base evaluation complete | COMPLETE | `results/phase5/evaluation/base/base_summary.json`; recomputed. |
| All adapter evaluations complete | **MISSING** | Only the pilot EN adapter on 50 sentences. *Run 12 finals plus 9 mid-run checkpoints × 3 languages.* |
| Full FLORES devtest comparisons available | **MISSING** | Only the base row. |
| Paired evaluation verified | PARTIAL | Verified for pilot; position-only matching; no adapter full evaluation to check. |
| Statistical analysis complete | **MISSING** | No cross-seed aggregation, no article-level bootstrap, corpus-BPB difference not reported. |
| Cross-language transfer matrix generated | **MISSING** | — |
| Scientific validity reviewed | PARTIAL | This audit; format control and schedule confound still open. |
| Results reproducible | PARTIAL | Seeds and budgets recorded; command lines, config and versions not; results not in git. |

---

## 13. Recommendations Before Phase 6

1. **Evaluate every adapter on full devtest.** Run `evaluate_transfer.py` on all 12 final adapters and all 9 mid-run checkpoints, with distinct run labels and `--base-results-dir results/phase5/evaluation/base`. Keep pilot outputs separate. Check that each run's 1,012 texts match the base file exactly, not just in count, and record the adapter path in each summary.
2. **Report both measures.** Report corpus BPB difference (primary) and mean per-sentence difference (secondary), plus mean ± SD over 3 seeds. Use bootstrap intervals that resample by article (recover article IDs from the raw FLORES files) and across seeds.
3. **Add a format control.** Options, as at least one condition:
   - an adapter trained on 200k tokens of shuffled or non-language text in the same format,
   - scoring that excludes the first token after the end-of-text token,
   - or reporting improvement relative to the EN-only effect on English.
4. **Remove the schedule confound** for the equal-exposure comparison: train monolingual runs with a 66.7k budget and their own full schedule, or use a constant learning rate after warmup.
5. **Log more.** Training loss per update, step-0 validation, update count, validation on all three languages for every run, and the full configuration with git commit and package versions. One log file per run (stop appending).
6. **Fix Phase 4** before using it in Phase 6. See §14.

---

## 14. Proposed Phase 6 Experimental Design (not run)

1. **Fresh gradient measurements are needed.** The Phase 4 gradients are degenerate and use a different setup.
2. **Measure on the base model and during training, kept apart:**
   - (a) at LoRA initialization, after a few warm-up steps so `B ≠ 0`, or using full-weight gradients;
   - (b) along the multilingual training run (per-language gradients at fixed token intervals, e.g. every 10k tokens, using the saved seed-specific data order);
   - (c) separately, the difference between independently trained adapters (Δ weights between the EN-, HI- and BN-only adapters). That is a *parameter* comparison, not gradient conflict.
3. **Parameters:** the exact Phase 5 trainable set (rank-8 `q_proj`/`v_proj` LoRA on all 36 layers). Report per layer and per module. Add full-weight gradients of the same modules on a subset of layers as a reference.
4. **Objective:** the same causal-LM loss as Phase 5, with the same end-of-text-token format, maximum length 512 and no truncation.
5. **Equal token budgets per language** for each gradient estimate (e.g. 8k tokens per language per measurement), with ≥ 3 independent data subsets to measure sampling variance.
6. **Conflict metrics:**
   - cosine similarity,
   - fraction of negative cosines at the mini-batch level,
   - gradient norms and norm ratios,
   - size of the conflicting component, ⟨gᵢ, gⱼ⟩⁻ / ‖gᵢ‖.
   - Cosine alone isn't enough; you also need norms, how often conflict occurs, and per-layer detail.
7. **Gate on conflict.** Use PCGrad only if (b) shows a meaningful rate of negative cosines in some layers *and* the Phase 5 matrix shows interference (the multilingual adapter worse than the matching monolingual adapter in some language, beyond the confidence interval).
8. **PCGrad experiment:** multilingual vs PCGrad-multilingual vs equal-weight multilingual with identical batches, token budget, learning-rate schedule and seeds. Log projection counts and sizes. Evaluate on the same matrix and confidence-interval protocol, including the format control.

---

## Read-Only Integrity Check

- `git status --porcelain` is identical at the start and end of the audit: only untracked `.DS_Store`, `reports/audits/`, `data/`, `reports/`, `results/`; HEAD is `54802fb`.
- The file fingerprint of all non-venv, non-`.git` files (SHA-256 of the sorted path, size and modification-time listing) is `942d000d3917b3c66138f48265a792a637509a2e8898f064f1b50aff8e18ec0c` both before and after the audit.
- No project file was modified, created or deleted during the audit. This report was written afterwards, at the user's explicit request, as `reports/audits/PHASE5_COMPLETION_AUDIT.md`.
