# BhashaProbe: Read-Only Codebase Audit and Technical Handoff

- **Audit date:** 2026-11-30
- **Project root:** `BhashaProbe/` (all paths below are relative to it)
- **Mode:** Static inspection only. I executed no project scripts. The only computations were in-memory reads of saved artifacts (`.npy`, `.npz`, `.json`, `.jsonl`) and offline tokenizer counts. They were run with `python -B`, outside the project tree, and wrote nothing to disk.
- **Evidence labels:** **Verified** = confirmed directly in code or an artifact. **Reported** = stated in docs or metadata, not checked independently. **Inferred** = a reasonable reading that isn't directly established. **Not found** = no evidence anywhere. **Unverified** = can't be checked with the files available.

> Note on documentation: the project has **no README, design doc, notebook, or experiment log**. Every claim about the research goal and the phase plan comes from the user's brief, not the repository. Statements about intent are therefore Reported (by the user), and everything else is checked against code and artifacts.

---

## 1. Executive Summary

BhashaProbe is a small, script-based research codebase: about 3,900 lines of Python across 27 files. It contains data download and preparation scripts, zero-shot baseline evaluation of `Qwen/Qwen3-4B`, and a "Phase 4" analysis. That analysis has two parts: (a) language-specific LoRA gradients and their cosine similarity, and (b) layer-wise linear CKA between mean-pooled hidden states of FLORES-200 sentences aligned across English, Hindi and Bengali.

**What is solid (Verified):**
- The datasets are downloaded, checksummed (raw files only), and split deterministically. A leakage audit ran and removed one EN–BN training row.
- The saved CKA matrices are **numerically correct**. I recomputed linear CKA independently from the saved representations and the maximum absolute difference was ≤1.1e-14. The earlier FP16 pooling overflow bug was real: the backup representations contain a non-finite value at Bengali example 58, layer 35, dimension 4. The FP32-accumulation fix removed it.
- The gradient cosine implementation is the textbook formula, computed in float64.

**What is wrong or fragile:**
1. **The Phase 4 gradient measurement is degenerate (Critical, Verified).** Gradients are taken at LoRA *initialisation*, where PEFT sets `B = 0`. As a result, **every `lora_A` gradient is exactly zero**: 20,480 of the 40,960 dimensions in every saved vector. The remaining `lora_B` gradient equals `s · (∂L/∂W) · Aᵀ`, a projection of the true weight gradient onto 4 *random* directions set by the seed. Gradients for the **same language** under different seeds have cosine 0.43 (seed 42 vs 123) and **−0.19** (seed 42 vs 2026). So the "language gradient direction" is mostly an artefact of the random A matrix. Cross-language cosines are only comparable within one seed.
2. **Hindi and Bengali gradients come from truncated text (Critical, Verified).** `max_length=96`, but the Qwen tokenizer gives Hindi a mean of 124 tokens and Bengali 145 tokens per FLORES sentence, against 29 for English. That means 41 of 64 HI sentences and 49 of 64 BN sentences were cut off, and no EN sentences were.
3. **`compute_cka.py` cannot currently run (High, Verified).** `main()` calls `linear_cka(..., context=...)` (lines 169–174), but `linear_cka(x, y)` (line 42) takes no `context` argument, so it raises `TypeError`. Three tests in `tests/test_phase4_numerics.py` expect error messages that the current `linear_cka` doesn't produce ("non-finite", "Degenerate", "same number"). They would fail (Inferred from static analysis; tests not run). The CKA artifacts on disk were produced by an earlier version of the file.
4. **The Phase 4 result files disagree with each other (High, Verified).** `gradient_similarity_summary.json`, `gradient_cosine_matrix.csv` and `plots/gradient_cosine.png` come from **seed 42**. The top-level `language_gradients.npz` and `gradient_metadata.json` were overwritten later by the **seed 2026** run. `validate_phase4.py` then checks the npz from one seed and the CSV from another.
5. **Phase 3 baselines have concrete evaluation bugs (High, Verified):**
   - XorQA scores against the **English** gold answers (`answers`) while the prompt asks for a Hindi or Bengali answer. The `translated_answers` field is ignored, so EM = 0.0 in both languages.
   - In XQuAD, 5 of 20 prompts per language exceed 2,048 tokens. They are right-truncated, which deletes the question and the assistant header, and those examples produce identical garbage outputs.
   - QA and summarisation used only n = 20.
   - There are no English QA or summarisation baselines at all.
6. **Phases 5 and 6 are not implemented (Verified).** There is no training loop, optimiser, LoRA fine-tuning script, adapter checkpointing, transfer-matrix evaluator, or PCGrad code anywhere.

**Bottom line:** Phases 1–2 are implemented with gaps. Phase 3 is partially implemented, with invalid numbers for XorQA and part of XQuAD. Phase 4 produced artifacts with a correct CKA computation, but the gradient methodology doesn't support conclusions about language gradient directions. Phases 5–6 are absent. **Phase 5 should not start until the gradient measurement, the truncation, the code/artifact mismatch, and the Phase 5 data and evaluation design are fixed** (see §17).

---

## 2. Project Directory Structure

Sizes are from `du -sh`. Counts exclude `venv/`. There are 141 non-venv files in total.

```
BhashaProbe/
├── .gitignore                    # ignores data/raw, data/processed, models/base, models/adapters, __pycache__, .venv/ (NOT venv/), *.log
├── configs/phase3.yaml           # 4 KB; NOT read by any code (Verified: no yaml import anywhere)
├── reports/phase3/environment-lock.txt  # pip freeze (no peft)
├── reports/phase4/environment-lock.txt  # pip freeze (adds peft==0.22.0; drops torchaudio/torchvision)
├── data/ (39 MB)
│   ├── manifests/datasets.yaml, checksums.sha256   # checksums cover raw files only
│   ├── raw/samanantar/{en-hi,en-bn}/sample.jsonl     # 10,000 rows each
│   ├── raw/flores200/{en-hi,en-bn}/{dev,devtest}.jsonl
│   ├── raw/indicgenbench/{crosssum_in,xquad_in,xorqa_in}/*.json  # hi, bn × dev, test
│   └── processed/translation/samanantar/{en-hi,en-bn}/{train,validation,test}.jsonl
│       └── en-bn/train.jsonl.pre_leakage_audit       # backup made by check_leakage.py --apply-exclusions
├── scripts/data/ (68 KB)         # download_*, prepare_samanantar, check_leakage, check_flores_leakage, validate_phase2
├── src/ (224 KB)
│   ├── models/load_model.py
│   ├── evaluation/{common,translation,qa,summarization,perplexity,save_metadata,summarize_results,inspect_datasets}.py
│   ├── analysis/{aligned_data,extract_gradients,gradient_similarity,extract_representations,compute_cka,validate_phase4}.py
│   └── visualization/phase4_plots.py
├── tests/ (20 KB)                # test_cka.py, test_phase4_numerics.py (unittest)
├── reports/ (3.3 MB)             # data_quality/*, phase3/baseline_metrics.{csv,json}
├── results/ (288 MB)
│   ├── phase3/{metrics,predictions,logs}/
│   └── phase4/{representations,backups,cka,gradients(+seed_42,seed_123,seed_2026),plots,logs(empty)}/
└── venv/ (1.7 GB)                # Python 3.14.6 virtualenv
```

- **No git repository** (`git status`: "fatal: not a git repository"). **Verified.**
- **No notebooks, README, docs, or experiment configs for Phases 4–6.** Not found.
- **No `models/` directory** (the `.gitignore` mentions `models/base`, `models/adapters`). No checkpoints or adapters anywhere. Not found.
- **Model weights** are outside the project, in the Hugging Face cache: `~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c/` with 3 safetensors shards. This is the only snapshot, and `refs/main` points to it. **Verified** (filesystem). That the runs used this snapshot is **Inferred**; no run recorded a revision.
- How to run: every `src` module uses package-relative imports (`from evaluation.common import ...`), so scripts must be run with `PYTHONPATH=src` or from inside `src/`. `inspect_datasets.py` uses `from common import ...` and must be run from `src/evaluation`. None of this is documented.

---

## 3. Research Objective and Experimental Scope

- **Objective (Reported by user):** to explain how cross-language gradients and representation geometry relate to positive and negative transfer in multilingual LLM fine-tuning, for EN, HI and BN with Qwen3-4B, possibly mitigated with PCGrad.
- **What the code actually covers (Verified):**
  - Zero-shot baselines: translation EN↔HI and EN↔BN on FLORES dev; QA (XQuAD-IN, XorQA-IN) and cross-lingual summarisation (CrossSum-IN) **for HI and BN only**; LM loss on Samanantar test sentences.
  - A static, pre-training snapshot of (a) LoRA-init gradients of a plain-text causal-LM loss on 64 FLORES-dev sentences per language, and (b) linear CKA on 128 FLORES-dev sentences per language.
  - **No fine-tuning and no transfer measurement.** No code links gradient or representation statistics to transfer outcomes.

---

## 4. Environment and Model Configuration

### 4.1 Environment

| Item | Value | Source | Status |
|---|---|---|---|
| Python | 3.14.6 (Homebrew) | `venv/pyvenv.cfg`; `results/phase3/logs/run_metadata.json` | Verified |
| PyTorch | 2.15.0 | both lock files; `run_metadata.json`; `representations/metadata.json` | Verified |
| Transformers | 5.23.0 | lock files; metadata | Verified |
| PEFT | 0.22.0 | `reports/phase4/environment-lock.txt:49`; `venv/.../peft-0.22.0.dist-info` | Verified |
| accelerate / datasets / sacrebleu / rouge_score / numpy | 1.16.0 / 5.1.0 / 2.6.0 / 0.1.2 / 2.5.5 | lock files | Verified |
| mlx / mlx-metal | 0.32.4 (installed, never imported) | lock files; grep | Verified |
| Not installed | pytest, COMET/unbabel-comet, evaluate, bitsandbytes, wandb/tensorboard/mlflow | `venv/lib/python3.14/site-packages` listing | Verified |
| Device | `choose_device()`: CUDA → MPS → CPU | `src/models/load_model.py:9-16` | Verified |
| Device actually used | `mps` (Apple Silicon) | `run_metadata.json`, `representations/metadata.json`, `gradient_metadata.json` | Verified |
| Hardware limits | Not recorded anywhere | n/a | Not found |

### 4.2 Model

| Item | Value | Source | Status |
|---|---|---|---|
| Model ID | `Qwen/Qwen3-4B`, overridable with env `BHASHAPROBE_MODEL` | `load_model.py:6` | Verified |
| Architecture | `Qwen3ForCausalLM`; 36 layers; hidden 2560; 32 Q heads / 8 KV heads; head_dim 128; intermediate 9728; vocab 151936; tied embeddings; native dtype **bfloat16**; max_position_embeddings 40960 | HF cache `config.json` | Verified |
| Revision | **Not pinned.** `from_pretrained` has no `revision=` argument. `configs/phase3.yaml:8` says `revision: main`, but no code reads the config. Every saved metadata file has `model_commit_hash`/`model_revision: null`. | `load_model.py:39-49`; metadata JSONs | Verified |
| Probable snapshot | `1cfa9a7208912126459214e8b04321603b3df60c` (the only cached snapshot) | HF cache | Inferred |
| Loading | `AutoTokenizer` and `AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=False)`, then `.to(device)` and `.eval()` | `load_model.py:39-52` | Verified |
| Precision | **FP16 on MPS/CUDA**, FP32 on CPU, unless overridden. The model's native dtype is BF16. | `load_model.py:27-30` | Verified |
| Quantisation | None | grep | Verified |
| Pad token | Set to EOS if missing. The cached tokenizer already defines `pad_token = <|endoftext|>`. | `load_model.py:54-55`; `tokenizer_config.json` | Verified |
| BOS | Tokenizer has `add_bos_token: False`, `bos_token: None`, so no BOS is prepended in the LM, gradient or CKA paths | `tokenizer_config.json` | Verified |
| Generation | Chat template with `enable_thinking=False`; greedy (`do_sample=False`); `eos_token_id=<|im_end|>`; **right-truncation of the whole formatted prompt to `max_input_tokens=2048`** | `load_model.py:60-113` | Verified |
| Context used | 2048 (generation prompts), 512 (LM loss), 256 (CKA), 96 (gradients) | respective scripts | Verified |

---

## 5. Dataset Inventory and Data Preparation

### 5.1 Samanantar (training pool)

- **Source:** `ai4bharat/samanantar`, configs `hi` and `bn`, split `train`, **streamed**. License in the manifest: CC-BY-NC-4.0. Sources: `scripts/data/download_samanantar.py:11-43`; `data/manifests/datasets.yaml:11-32`. Verified.
- **Sampling:** a streaming `shuffle(seed=42, buffer_size=100_000)`, keeping the first 10,000 non-empty pairs per language (`download_samanantar.py:18-20, 40-78`). The `source_idx` values span 23–8,869,990 (HI) and 6–6,903,659 (BN), so the sample isn't just the head of the stream. This is not a uniform random sample of the corpus (bounded-buffer shuffle). Verified (indices) and Inferred (sampling bias).
- **Dataset revision:** the manifest says `version: main`, but `load_dataset` takes no `revision`. Not pinned. Verified.
- **`data_source` field:** `None` for all 20,000 rows, so there's no per-source provenance. Verified.
- **Preprocessing** (`scripts/data/prepare_samanantar.py`):
  - NFC normalisation and whitespace collapsing (lines 18-26).
  - Drop rows where source or target is empty (102-104).
  - Drop rows where source and target are identical after casefolding (106-108).
  - Drop rows where `len(src)<5` or `len(tgt)<2` (110-112), or where either side is longer than 2000 characters (114-116).
  - Exact (casefolded) **pair** deduplication within each language pair (118-124).
  - Verified.
- **Split method:** SHA-256 of the casefolded English source, bucketed `% 100`: 80/10/10 for train/validation/test (lines 29-44). The same English sentence always lands in the same split, **including across the two language pairs**. Verified.
- **Counts** (`reports/data_quality/phase2_audit.json`, and current `wc -l`):

  | Pair | train | validation | test |
  |---|---|---|---|
  | en-hi | 7,988 | 989 | 1,023 |
  | en-bn | 8,009 now (8,010 before the leakage fix) | 963 | 1,027 |

  Raw samples had 9,976 (HI) and 9,961 (BN) unique English sources. 19 English sentences appear in both processed pairs. **Verified** (computed in memory).
- **Language pairs are kept separate.** EN appears only as the source side of two *different, non-parallel* samples. There is **no 3-way-parallel EN–HI–BN training data** and **no EN-target data**. Verified.
- **Processed-file checksums:** not in `checksums.sha256`, which lists 18 raw files, all re-verified OK during this audit. Verified.

### 5.2 FLORES-200 (evaluation and analysis)

- `facebook/flores`, configs `eng_Latn-hin_Deva` and `eng_Latn-ben_Beng`, splits `dev` (997) and `devtest` (1,012) (`scripts/data/download_flores.py`). License per manifest: CC-BY-SA-4.0. Not revision-pinned. Verified.
- The English side of `en-hi/dev` and `en-bn/dev` is identical row by row, so the data is 3-way parallel. `aligned_data.py:40-53` checks this with an exception on mismatch. Verified.
- **Usage overlap:** FLORES **dev** is used by the Phase 3 translation baseline (first 100 rows), Phase 4 CKA (first 128 rows) and Phase 4 gradients (first 64 rows). `devtest` is reserved as `final_split` in the unused config. Verified.

### 5.3 IndicGenBench (evaluation only)

- Downloaded from GitHub `raw.githubusercontent.com/google-research-datasets/indic-gen-bench/main` (`scripts/data/download_indicgenbench.py`). Pinned to the `main` branch, not a commit. Each file has a `canary` field. The manifest marks `training_usage: prohibited` and `license_review_required: true`. Verified.
- Sizes (dev/test): CrossSum EN→HI 463/481, EN→BN 153/155; XQuAD HI and BN 111/1190 each; XorQA HI 499/539, BN 500/539. Verified (`phase2_audit.json`).
- Field semantics, Verified by inspecting records:
  - **CrossSum:** `text` is an English article and `summary` is in the target language.
  - **XQuAD-IN:** `context`, `question` and `answers` are all in HI or BN.
  - **XorQA-IN:** `context` is **English**, `question` is HI or BN, `oracle_question` is English, `answers` is **English**, and `translated_answers` is in HI or BN. Records carry `"split": "train"` metadata inherited from upstream even inside the dev file.

### 5.4 Leakage controls

- **Cross-split leakage:** `validate_phase2.py:123-140` checks English-source overlap between train, validation and test within each pair. The audit report passed with no errors. Verified (code) and Reported (the console run itself wasn't saved).
- **Train vs evaluation:** `check_leakage.py` hashes NFC- and whitespace-normalised **English** text. It compares Samanantar **train only** (line 95) against:
  - FLORES **devtest only** (line 122),
  - CrossSum articles and their sentences,
  - XorQA contexts, their sentences, and `oracle_question`.

  It does **not** check FLORES dev (used for every baseline and analysis), Samanantar validation or test, the HI or BN target side, or XQuAD. That last gap is a design choice explained in the script's notes.
- **Provenance gap (Verified):** `train.jsonl.pre_leakage_audit` (8,010 rows, 00:30 Nov 17) differs from the current `en-bn/train.jsonl` (8,009 rows) by exactly one row: `samanantar_bn_10348`, `"he said."`. The current train file is byte-identical to `reports/data_quality/leakage/filtered_training/en-bn/train.jsonl`. However, `summary.json`, `overlaps.jsonl` and `excluded_samanantar_training.jsonl` were overwritten one minute later (00:31) by a re-run that found **0** overlaps. **The record of what was excluded, and why, is lost.**
- **Fragility:** re-running `prepare_samanantar.py` would silently restore the leaked row, because it rewrites `train.jsonl` from raw.
- `check_flores_leakage.py` (casefolded exact match of train vs FLORES devtest English) wrote an empty `flores_leakage.txt`, meaning 0 overlaps. Verified.

---

## 6. Phase 3: Baseline Evaluation

All runs were zero-shot. The model was FP16 on MPS, decoding was greedy, the chat template was used with thinking disabled, and the first N records were taken (`records[:limit]`, not random). `configs/phase3.yaml` (`max_examples: 100`) is **not used**: limits come from CLI defaults or arguments.

### 6.1 Translation (`src/evaluation/translation.py`)
- **Data:** FLORES dev, first 100 rows, directions en→hi, hi→en, en→bn, bn→en (lines 140-145). Prompt at lines 23-40. `max_new_tokens=256`.
- **Metrics:** sacreBLEU (`tok:13a`, default) and chrF++ (`CHRF(word_order=2)`), both corpus-level (lines 92-112). No COMET. Signatures are saved. Verified.
- **Results** (`results/phase3/metrics/translation_dev.json`, Verified):

  | Dir | n | BLEU | chrF++ |
  |---|---|---|---|
  | en→hi | 100 | 14.79 | 38.05 |
  | hi→en | 100 | 29.42 | 56.09 |
  | en→bn | 100 | 5.58 | 32.61 |
  | bn→en | 100 | 22.49 | 51.17 |

- **Caveat:** 13a tokenisation for Devanagari and Bengali targets makes BLEU less meaningful there, so chrF++ is the better primary metric. No confidence intervals.

### 6.2 Question answering (`src/evaluation/qa.py`, `src/evaluation/common.py`)
- **Data:** IndicGenBench XQuAD-IN and XorQA-IN dev, **HI and BN only**, **n = 20** each (the script default is 100, so a smaller `--limit` was passed). Prompts are in the target language (lines 23-55). `max_new_tokens=96`.
- **Metrics:** SQuAD-style EM and token-F1 after Unicode normalisation (punctuation removed, lowercased, no article stripping) (`common.py:115-135`, `qa.py:58-107`). Verified.
- **Results** (Verified):

  | Task | Lang | n | EM | F1 |
  |---|---|---|---|---|
  | XQuAD | hi | 20 | 0.00 | 0.283 |
  | XQuAD | bn | 20 | 0.10 | 0.382 |
  | XorQA | hi | 20 | 0.00 | 0.050 |
  | XorQA | bn | 20 | 0.00 | 0.017 |

- **Bug 1, XorQA reference language (Verified):** `extract_qa_fields` takes the first of `["answers", "answer", ...]` (`common.py:186-195`). For XorQA that is the **English** `answers` field, while the prompt asks for a Hindi or Bengali answer. Example: reference `['Raja Harishchandra']`, prediction `'उत्तर: डाडासहेब फलके'`. `translated_answers` is never used. **XorQA scores are invalid.**
- **Bug 2, prompt truncation (Verified):** `generate_text` right-truncates the *formatted* prompt at 2048 tokens (`load_model.py:83-88`). Examples 9–13 of XQuAD (both HI and BN) produce 2,116–2,177-token prompts (Inferred by re-tokenising with the cached tokenizer and the Qwen chat format). Truncation deletes the question and the assistant turn. Their saved predictions are **identical continuations of the passage** (for example, BN rows 9–13 all start `'িকাগো বিশ্ববিদ্যালয়ের ...'`). That's **25% of the XQuAD sample** affected.
- **Bug 3, answer formatting:** answer prefixes such as `"उत्तर:"` aren't stripped, and native digits aren't normalised (prediction `'14%'` vs reference `'১৪%'` scores F1 = 0). Verified (example rows).

### 6.3 Summarisation (`src/evaluation/summarization.py`)
- **Data:** CrossSum-IN, English article → HI or BN summary, dev, **n = 20**. `max_new_tokens=160`. Articles are at most 1,329 tokens, so no truncation problem (Inferred via tokenizer).
- **Metric:** a custom **whitespace-token ROUGE-L F1** (lines 20-69). The installed `rouge_score` isn't used. There's no Indic tokenisation or normalisation. Verified.
- **Results:** HI 0.120, BN 0.058 (Verified). Not comparable to published CrossSum numbers.

### 6.4 Language modelling (`src/evaluation/perplexity.py`)
- **Data:** first 200 rows of Samanantar `test.jsonl` per pair. EN (source side) and target side are scored separately. Note that EN is scored twice, on two different subsets (lines 102-140). Verified.
- **Computation:** one sequence at a time, `max_length=512`, HF causal-LM loss (token-mean NLL). It's re-weighted by `attention_mask.sum() - 1` to get total NLL, then `exp(min(mean_nll, 20))` (lines 28-68). This is correct token-level NLL. Verified.
- **Tokenizer-independent metric:** **not implemented.** Only `tokens_per_character` and `characters_per_token` (Python code points) are saved. There's no bits-per-byte or bits-per-character.
- **Results** (Verified). The nats/char column is **my derivation** (`mean_nll × num_tokens / num_characters`) and is Inferred:

  | Lang (pair) | tokens | chars | mean NLL/token | PPL | tokens/char | **nats/char (derived)** |
  |---|---|---|---|---|---|---|
  | en (en-hi) | 3,999 | 18,979 | 3.942 | 51.5 | 0.211 | 0.831 |
  | hi | 15,997 | 17,605 | 1.387 | 4.00 | 0.909 | 1.260 |
  | en (en-bn) | 2,895 | 13,591 | 4.205 | 67.0 | 0.213 | 0.896 |
  | bn | 13,473 | 12,982 | 1.400 | 4.06 | 1.038 | 1.453 |

  Per-token perplexity makes HI and BN look *easier* than EN (PPL 4 vs 52). That's an artefact of 4–5× higher tokenizer fertility. Per character, HI and BN are clearly *harder* (1.26–1.45 vs 0.83–0.90 nats/char).

### 6.5 Tokenisation analysis
- There is no dedicated script. The only measurements are `tokens_per_character` in the LM diagnostics.
- My offline count on the Phase 4 FLORES sentences (first 128), Inferred: mean tokens per sentence is EN 29.8, HI 128.3, BN 148.0. Bytes per token is EN 4.62, HI 2.76, BN 2.48.

### 6.6 Reproducibility of Phase 3
- The prediction files have exactly the row counts that the metrics claim (100/20). Verified.
- `run_metadata.json` was written by a separate script (`save_metadata.py`) on 2026-11-21T23:44Z, after the translation runs (Nov 20). It isn't linked to any specific run, and model and tokenizer commit hashes are `null`. Verified.
- There are no per-run logs, CLI arguments, or seeds. Exact `--limit` values used for QA and summarisation aren't recorded, except implicitly through n = 20. **Not fully reproducible.**

---

## 7. Phase 4: Gradient Extraction (`src/analysis/extract_gradients.py`)

### 7.1 Procedure as implemented (Verified)
1. **Inputs:** `results/phase4/representations/aligned_examples.jsonl`. These are the first 128 FLORES-dev rows with `en`, `hi` and `bn` fields from `aligned_data.py`, truncated to `--limit 64` (lines 185-188). The **same 64 parallel sentences** are used for each language, in the same order.
2. **Model:** `load_model()` gives FP16 on MPS. PEFT `LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj","v_proj"], layers_to_transform=[35], layers_pattern="layers")` (lines 205-219). `verify_last_layer_only` asserts that every trainable name contains `layers.35.` (39-52). Then `model.eval()` (line 226).
3. **Trainable parameters** (`gradient_metadata.json`). Shapes follow from the Qwen config and LoRA rank. The total of 40,960 matches the stored count.

   | Name | Shape | Numel |
   |---|---|---|
   | `base_model.model.model.layers.35.self_attn.q_proj.lora_A.default.weight` | 4 × 2560 | 10,240 |
   | `...q_proj.lora_B.default.weight` | 4096 × 4 | 16,384 |
   | `...v_proj.lora_A.default.weight` | 4 × 2560 | 10,240 |
   | `...v_proj.lora_B.default.weight` | 1024 × 4 | 4,096 |

4. **Objective:** a plain-text **causal LM loss** (`labels=input_ids`). There's no chat template and no translation formatting. `max_length=96` with right truncation and no BOS (lines 87-107).
5. **Batching:** batches of 8 consecutive examples. Each example gets its own forward and backward pass, and gradients accumulate in `.grad` (86-118). They're then divided by the valid count (131-134), which gives the mean over examples of per-example *token-averaged* loss gradients.
6. **Flattening:** parameters are concatenated in `named_parameters()` order. `grad is None` becomes zeros (55-71). The cast is to float32, and the saved arrays are float64.
7. **Global gradient:** `np.average(batches, weights=counts)` (317-321). All counts are 8, so this equals the plain mean. Verified numerically.
8. **Storage:** `results/phase4/gradients/language_gradients.npz` with keys `en, hi, bn` (40960,) and `{lang}_batches` (8, 40960). Plus `gradient_metadata.json`. The output directory is **hard-coded** (244-246).
9. **Seeds:** `random`, `numpy` and `torch.manual_seed` are set (18-21). There's no `torch.mps.manual_seed` and no deterministic-algorithm flags. Since inputs are fixed and dropout is 0, **the only thing the seed changes is the random init of `lora_A`.**

### 7.2 Artifacts
- `seed_42/`, `seed_123/` and `seed_2026/` each hold an npz and metadata that differ only in `"seed"`. Verified.
- **The top-level `language_gradients.npz` is byte-identical to `seed_2026/`** (SHA-256 `cad5b942…`). Verified.
- The script has no `--output-dir`, so the `seed_*` folders were created by hand (copying) or by an unrecorded script variant. Inferred.

### 7.3 Critical methodological findings
- **(C1) Half of every gradient vector is identically zero.**
  - Verified: ‖g‖ over the `q.A` and `v.A` slices = 0.0 for all languages and seeds.
  - Cause: PEFT initialises `lora_B = 0` by default, and no adapter update happens (`"adapter_updates": 0`). So `∂L/∂A = s·Bᵀ(∂L/∂h)xᵀ = 0`.
  - The only non-zero part is `∂L/∂B = s·(∂L/∂W)·Aᵀ` with `s = α/r = 2`. That's the full weight gradient of `W_q` and `W_v` projected onto 4 random Kaiming-initialised directions.
- **(C2) The measured direction depends on the seed, not just the language.**
  - Same-language cosine across seeds (Verified, computed): EN 0.43 / −0.19, HI 0.34 / −0.12, BN 0.34 / −0.24 (seed 42 vs 123 / 42 vs 2026).
  - Cross-language cosines are comparable only *within* one seed, where A is shared. They then estimate a noisy, rank-4 random projection of the full-weight gradient inner product.
- **(C3) Truncation asymmetry.**
  - With `max_length=96`, **41/64 HI and 49/64 BN sentences are truncated; 0/64 EN** (Inferred from offline tokenisation with the cached Qwen tokenizer).
  - HI and BN gradients are therefore computed on sentence *prefixes*, about 77% and 66% of the mean length, while EN uses full sentences.
- **(C4) Scope.**
  - One layer (35 of 36, the last), two modules, rank 4, 64 sentences, 8 batches.
  - The objective (monolingual next-token prediction on FLORES) is **not** the intended Phase 5 objective.
- **(H1) Precision.**
  - The forward and backward pass runs in FP16 on MPS with no loss scaling, although the model is natively BF16.
  - Whether PEFT kept the adapter weights in FP32 (`autocast_adapter_dtype`) is Unverified.
  - No gradient underflow or overflow check is logged. Only a finite-loss check exists (lines 111-114).
- **(H2) Loss normalisation.** Per-example token-mean loss gives each sentence equal weight even though HI and BN contain 4–5× as many tokens. That's a defensible choice, but it's undocumented relative to the planned training objective.

---

## 8. Phase 4: Gradient Similarity Analysis (`src/analysis/gradient_similarity.py`)

### 8.1 Implementation (Verified)
- **Cosine** (lines 25-42): `np.dot(x,y) / (‖x‖₂‖y‖₂)` in float64. It raises on a zero denominator, with no epsilon. This **matches cos(gᵢ,gⱼ) = gᵢᵀgⱼ / (‖gᵢ‖‖gⱼ‖)** exactly.
- **Flattening and alignment:** vectors come from the same fixed parameter order, and shapes are checked to be equal for batch matrices (139-144). Mismatched tensors can't be mixed silently, but the code never checks parameter *names*. It relies on identical PEFT ordering.
- **Outputs:**
  - Global 3×3 cosine matrix (99-117).
  - Global gradient L2 norms (125-128).
  - Per-batch paired cosines (batch *i* of EN and batch *i* of HI contain the same 8 parallel sentences), with mean, std, min, max, the fraction of negative scores ("conflict frequency"), and a percentile bootstrap 95% CI over 8 batches (5,000 resamples, seed 42) (45-75, 146-180).
- **Missing:**
  - Per-layer or per-module cosine.
  - Per-example cosine.
  - Projection or conflict magnitude.
  - Aggregation across seeds.
  - The input path is hard-coded to the top-level npz (8-10), so the script only analyses whichever seed last overwrote it.

### 8.2 Results (Verified; recomputed from each npz)

| Seed | global cos EN–HI | EN–BN | HI–BN | batch-mean EN–HI | EN–BN | HI–BN | min batch cos | ‖g‖ EN / HI / BN |
|---|---|---|---|---|---|---|---|---|
| 42 (= saved summary/CSV/plot) | 0.546 | 0.690 | 0.816 | 0.388 | 0.476 | 0.605 | 0.34 | 0.095 / 0.058 / 0.053 |
| 123 | 0.481 | 0.526 | 0.694 | 0.311 | 0.322 | 0.468 | 0.24 | 0.129 / 0.059 / 0.059 |
| 2026 (= top-level npz) | 0.514 | 0.577 | 0.811 | 0.352 | 0.372 | 0.610 | 0.26 | 0.119 / 0.072 / 0.064 |

- **Consistent across all three seeds (Inferred):** HI–BN > EN–BN ≥ EN–HI, and the EN gradient norm is 1.6–2.2× the HI or BN norm.
- **No negative cosines anywhere** (`negative_fraction = 0` everywhere). Under this setup, "gradient conflict" in the PCGrad sense was **never observed**.
- **Per-module (Verified, computed):** the `v_proj.B` slice dominates the norm, about 0.05–0.13 against 0.01–0.04 for `q_proj.B`. Module-level cosines differ a lot, for example seed 42 `q.B` EN–HI 0.14 vs `v.B` EN–HI 0.63. So the global cosine is mostly a `v_proj` statistic.
- **Stale artifact:** `gradient_similarity_summary.json` and `gradient_cosine_matrix.csv` (19:58:44) match **seed 42** exactly. They predate the 20:11:41 overwrite of the top-level npz by seed 2026. Verified (timestamps plus recomputation).
- **Justification of aggregation:** concatenating `q` and `v` B-slices into one vector weights modules by gradient magnitude. With half the vector structurally zero, the cosine is unaffected (zeros add nothing to dot products or norms), but the reported "dimension = 40,960" overstates the effective dimension, which is 20,480.

---

## 9. Phase 4: CKA Representation Analysis

### 9.1 Representation extraction (`src/analysis/extract_representations.py`) (Verified)
- **Inputs:** the 128 aligned FLORES-dev sentences per language, processed one sentence at a time (so no padding). `max_length=256` (line 174), right truncation. My offline count shows 3/128 HI and 6/128 BN truncated, 0 EN (Inferred). No BOS. Raw text with no template.
- **Model:** FP16 by default (`--dtype`, lines 166-169). The metadata confirms `model_dtype: float16` and `mps`.
- **Representations:** `output_hidden_states=True`, giving **37 hidden states**: the embedding output, then 36 decoder layers. In HF the last one is after the final RMSNorm. Each is **attention-mask mean-pooled over tokens** (sentence-level), accumulated in FP32 (`mean_pool`, lines 41-60). There are finite checks before and after pooling (97-109), and a finite check on the serialized array (118-122).
- **Saved:** `{en,hi,bn}_representations.npy`, shape **(128, 37, 2560) float32**, plus `metadata.json`. The results are staged and then atomically replaced, with a timestamped backup of the previous results (133-146, 218-268).

### 9.2 CKA (`src/analysis/compute_cka.py`)
- **Formula:** `linear_cka(x, y)` (lines 42-81) does the following:
  1. Casts to float64.
  2. Centres columns (feature-wise over examples).
  3. Computes `K = XXᵀ` and `L = YYᵀ`.
  4. Returns `Σ(K∘L) / (‖K‖_F‖L‖_F)`.

  For symmetric K and L that is `tr(KL)/(‖K‖_F‖L‖_F) = ‖YᵀX‖²_F / (‖XᵀX‖_F‖YᵀY‖_F)`, which is **standard (biased) linear CKA** (Kornblith et al., 2019). **Verified** analytically, and numerically: my independent feature-space implementation reproduced every stored diagonal and spot-checked off-diagonal entries to ≤1.1e-14.
- **Pairs and layers:** EN–HI, EN–BN and HI–BN. Full 37×37 cross-layer matrices are saved to `results/phase4/cka/cka_matrix_{a}_{b}.npy`. Same-layer values go to `same_layer_cka.csv` and the summary to `cka_summary.json`.
- **Numerical stability:** float64 Gram matrices with n = 128. The only guard is a zero denominator. `center_features()` and `_validate_matrix()` (lines 19-39) are **defined but unused**.
- **(H) Current code is broken:** lines 169-174 pass `context=...` to `linear_cka`, which doesn't accept it, so this raises `TypeError` on the first call. Verified statically. File timestamps show `compute_cka.py` was edited at 20:03:03, **after** the CKA artifacts were written (19:44:46–51). The artifacts therefore came from a previous version of the file. Inferred: a version whose `linear_cka` accepted `context` and validated input, as `tests/test_phase4_numerics.py` (written 19:33) expects.

### 9.3 The FP16 CKA bug and its fix
- **Original issue (Verified from artifacts):** `results/phase4/backups/representations_20261130T141430Z/bn_representations.npy` contains exactly **one non-finite value, at example 58, hidden state 35, feature 4**.
  - Inferred mechanism: summing up to 256 FP16 token activations (|h| up to about 1,200 at layer 35) overflows FP16's maximum of 65,504.
  - `tests/test_phase4_numerics.py:60-63` references the same coordinates.
- **Fix (Verified):** `mean_pool` now upcasts to FP32 before masking and summing (`extract_representations.py:49-60`), and finite checks were added.
- **Validation of the fix (Verified, computed):**
  - The current representations are all finite.
  - On the finite entries, |current − backup| ≤ 0.67 for EN, 0.21 for HI and 0.23 for BN. That's consistent with FP16 vs FP32 accumulation rounding, so nothing else changed.
  - Unit tests target the fix (`test_attention_mask_pooling_accumulates_in_float32`, `..._excludes_padding`, `..._rejects_all_padding`).
  - **However:** the *model* still runs in FP16. Hidden states themselves (not only their sums) can overflow at longer lengths. The code detects this but doesn't prevent it. BF16 or FP32 would be safer.

### 9.4 Results (Verified)

`cka_summary.json` (37 hidden states):

| Pair | mean same-layer CKA | std | layer 0 (embeddings) | final (post-norm) |
|---|---|---|---|---|
| EN–HI | 0.415 | 0.055 | 0.647 | 0.548 |
| EN–BN | 0.372 | 0.045 | 0.450 | 0.571 |
| HI–BN | 0.682 | 0.086 | 0.447 | 0.682 |

**Methodological observations** (all computed by me in memory; Inferred interpretation):
- **Massive-activation dominance:** at hidden state 18, a **single feature carries 91.5% of the centred variance** in EN (the top 5 carry 98.9%). At hidden state 35 the top feature carries 40.5%. Same-layer CKA is almost flat at about 0.41 (EN–HI) from layer 7 to 24, so mid-layer CKA is effectively measuring one or a few outlier dimensions.
- **Baseline:** CKA with HI rows randomly permuted (alignment broken) is 0.04 at layers 18 and 30, but 0.17 at layer 5 and 0.20 at layer 36. Aligned values are well above this, but the baseline isn't negligible at the ends. With n = 128 ≪ d = 2560, biased linear CKA is inflated, and debiased (unbiased-HSIC) CKA isn't implemented.
- **Confounds:** mean pooling over 4–5× more tokens for HI and BN, plus script and tokenizer differences, are uncontrolled.
- There are no confidence intervals and no repeated example subsets. A single deterministic run with n = 128.

---

## 10. Phase 4: Validation and Numerical Reliability

| Check | Where | Status |
|---|---|---|
| Representation arrays are 3-D, finite, same shape across languages | `validate_phase4.py:11-51` | Implemented. Would pass on current files (Inferred from my reads). |
| CKA values finite and in [0,1] | `validate_phase4.py:54-75` | Implemented. Current range 0.25–0.73 (Verified from matrices). |
| Gradients 1-D, finite, non-zero norm | `validate_phase4.py:78-110` (reads **top-level npz = seed 2026**) | Implemented. **Doesn't detect that 50% of dimensions are structurally zero.** |
| Cosine matrix 3×3, symmetric, unit diagonal, in [−1,1] | `validate_phase4.py:113-148` (reads **CSV = seed 42**) | Implemented. **Checks a different seed than the npz check.** |
| CKA unit tests: self = 1, scale invariance, range | `tests/test_cka.py` (3 tests) | Would pass against current `linear_cka` (Inferred). |
| CKA unit tests: symmetry, NaN/Inf rejection, constant-input "Degenerate", shape "same number", pooling tests | `tests/test_phase4_numerics.py` (9 tests) | **3 would fail** against current code (Inferred statically): `rejects_nonfinite_input` (NaN propagates, no raise), `rejects_constant_representation` (message is "Zero denominator"), `validates_shapes` (message "CKA requires the same aligned observations."). |
| Multi-seed gradients | `results/phase4/gradients/seed_*` | Data exist, but **no cross-seed analysis or aggregation code**. |
| Reference implementation comparison | n/a | **Not found** (my independent recomputation in this audit is the only one). |
| Test run logs | n/a | **Not found.** No CI, pytest config or saved test output. |

**Phase 4 conclusion: Implemented, validation incomplete.**
- The CKA numbers on disk are mathematically correct for their stated definition, and the overflow fix is evidenced.
- But the CKA script is currently broken, tests and code are out of sync, the gradient artifacts are internally inconsistent across seeds, and the gradient methodology (LoRA-B-only at init, truncated HI and BN, single layer) doesn't support claims about language-specific gradient directions.

---

## 11. Phase 5: Fine-tuning Infrastructure and Readiness

### 11.1 What exists
- **Training, fine-tuning, optimiser, scheduler, Trainer, checkpoint saving or loading, adapter merging, validation loss during training, experiment logging:** **Not found.** I grepped for `Trainer`, `optimizer`, `AdamW`, `.step(`, `save_pretrained` and `train(`, with no hits.
- **LoRA configuration:** exists only for gradient probing (`extract_gradients.py:205-219`): r = 4, α = 8, dropout 0.0, `bias="none"`, `target_modules=["q_proj","v_proj"]`, layer 35 only, 40,960 trainable parameters, and all roughly 4.0B base parameters frozen. **There is no training LoRA config.**
- **Reusable pieces:** `load_model()` (no revision pin), `evaluation/common.py` I/O, the Samanantar processed splits, `perplexity.evaluate_texts` (single-sequence NLL), and the translation, QA and summarisation evaluators (with the bugs in §6).

### 11.2 Objective alignment with Phase 4
- Phase 4's gradients use **monolingual plain-text next-token loss on FLORES** with **rank-4 q/v LoRA on the last layer only, at initialisation**.
- No Phase 5 objective is defined anywhere. Not found. The Samanantar data is EN→X *parallel translation* data, so a natural Phase 5 objective would be translation-formatted SFT, which is a different loss and data distribution.
- Unless Phase 5 trains with the same objective, parameter subspace and data distribution (or Phase 4 is re-run on the Phase 5 configuration), **Phase 4 gradient statistics cannot be used directly to explain Phase 5 transfer.**

### 11.3 Feasibility of the planned 4×3 transfer matrix

| Requirement | Status |
|---|---|
| EN-only training data | **Missing.** Samanantar gives EN only as the source side of EN–HI and EN–BN pairs. There's no defined "EN-only" condition (monolingual EN LM? EN→EN? EN source of both pairs?). |
| HI-only / BN-only training data | Available as the target side of Samanantar (7,988 and 8,009 train rows), but "HI-only" vs "EN→HI translation" isn't defined. |
| Balanced EN+HI+BN | No mixing or sampling code. |
| Token-budget control | **Not possible yet.** HI and BN need about 4.3–5× more tokens than EN for the same content, and nothing counts or caps tokens per language. Equal examples ≠ equal tokens ≠ equal steps ≠ equal compute. |
| EN evaluation column | **Missing** for QA and summarisation (the IndicGenBench files are HI and BN only). Only translation (X→EN) and LM loss could give an EN cell. |
| Comparable eval sets across languages | FLORES devtest is 3-way parallel and reserved. It's the best candidate for LM-loss/bpb transfer cells, but there's no evaluator for it. |
| Leakage prevention for training | A partial English-side exact check exists for train vs FLORES devtest and IndicGenBench. FLORES dev, the target side, and the validation and test splits aren't checked. Re-running `prepare_samanantar.py` would undo the one applied exclusion. |
| Seeds / multiple runs / CIs | No training seeds and no statistics code. |

**Readiness verdict: Not ready.** None of the Phase 5 components exist, and the design-level gaps (EN condition, token budgets, EN evaluation, objective alignment) must be settled before writing code.

---

## 12. Phase 6: PCGrad Infrastructure and Readiness

- **PCGrad or any gradient-surgery code:** **Not found** (grep for `pcgrad`, `project`, `surgery`; no training loop exists to hook into).
- **Reusable:** `calculate_batch_gradient` and `flatten_gradients` (`extract_gradients.py:55-140`) show per-language gradient flattening, but they zero the grads afterwards and don't write projected gradients back.
- **Required additions (not implemented):**
  1. A multi-task training loop that computes a separate backward pass, or a separate grad buffer, per language for each step on language-homogeneous micro-batches.
  2. Per-parameter or flattened projection `gᵢ ← gᵢ − (gᵢ·gⱼ / ‖gⱼ‖²) gⱼ` when `gᵢ·gⱼ < 0`, in a randomised order per step, for 3 tasks.
  3. Summation or averaging of the projected gradients, writing back into `.grad` before `optimizer.step()`.
  4. Correct handling of gradient accumulation: project per step on accumulated per-language grads, not per micro-batch.
  5. Handling of params whose `grad is None`.
  6. Logging of per-step pairwise cosines, conflict rates, projection magnitudes and norms.
  7. Matched baselines: plain multilingual with identical batches, steps and tokens.
  8. Memory planning: three gradient copies of the trainable LoRA params is small, but full-parameter variants on MPS would not be.
- **Note:** under the current Phase 4 measurement, **no pairwise conflicts (negative cosines) were observed**, so PCGrad's projection would never fire. Whether conflicts appear during real fine-tuning is unknown.

---

## 13. Existing Results and Metrics

| Result | File | Produced by | Notes |
|---|---|---|---|
| Phase 2 counts / script ratio | `reports/data_quality/phase2_audit.json` | `scripts/data/validate_phase2.py` | Predates the leakage fix (en-bn train 8,010). |
| Leakage summary | `reports/data_quality/leakage/summary.json` | `scripts/data/check_leakage.py` | Overwritten by a re-run; shows 0 overlaps even though 1 row was removed. |
| FLORES-devtest leakage | `reports/data_quality/flores_leakage.txt` (empty) | `check_flores_leakage.py` | 0 exact overlaps. |
| Translation baseline | `results/phase3/metrics/translation_dev.json` + 4 prediction files | `src/evaluation/translation.py` | §6.1 |
| QA baselines | `results/phase3/metrics/{xquad,xorqa}_{hi,bn}_dev.json` | `src/evaluation/qa.py` | XorQA invalid; 25% of XQuAD truncated. |
| Summarisation | `results/phase3/metrics/crosssum_{hi,bn}_dev.json` | `src/evaluation/summarization.py` | n = 20, whitespace ROUGE-L. |
| LM diagnostics | `results/phase3/metrics/language_model_diagnostics.json` | `src/evaluation/perplexity.py` | Per-token PPL; not comparable across languages. |
| Aggregated baselines | `reports/phase3/baseline_metrics.{csv,json}` | `src/evaluation/summarize_results.py` | Straight concatenation. |
| Aligned examples | `results/phase4/representations/aligned_examples.jsonl` (128) | `src/analysis/aligned_data.py` | FLORES dev rows 0–127. |
| Representations | `results/phase4/representations/*.npy` (128×37×2560 f32) | `extract_representations.py` | FP32-pooled, finite. |
| Pre-fix representations | `results/phase4/backups/representations_20261130T141430Z/` | same | Contains the non-finite BN value. |
| CKA | `results/phase4/cka/*` | earlier version of `compute_cka.py` | Numerically verified. |
| Gradients | `results/phase4/gradients/{,seed_42,seed_123,seed_2026}/` | `extract_gradients.py` | Top-level = seed 2026. |
| Gradient similarity | `results/phase4/gradients/gradient_similarity_summary.json`, `gradient_cosine_matrix.csv` | `gradient_similarity.py` | Seed 42 (stale relative to top-level npz). |
| Plots | `results/phase4/plots/*.png` (5) | `src/visualization/phase4_plots.py` | Gradient plot reflects seed 42 (inferred from timestamps and CSV). I didn't view the images. |
| Phase 5 / 6 results | n/a | n/a | Not found. |

---

## 14. Code Architecture and Important File Map

- **Style:** standalone `argparse` scripts. No package install (`setup.py`/`pyproject.toml` not found), no config system (YAML unused), output paths hard-coded relative to the current directory, and no logging framework (print statements, plus Python `logging` in one file).
- **Data flow:** `scripts/data/download_*` → `data/raw` → `prepare_samanantar` → `data/processed` → `check_leakage` / `validate_phase2` → `src/evaluation/*` → `results/phase3` → `summarize_results` → `reports/phase3`. Separately: `aligned_data` → `extract_representations` → `compute_cka` → `phase4_plots`, and `extract_gradients` → `gradient_similarity` → `phase4_plots`, with `validate_phase4` reading all of it.

### Compact implementation map

| Component | File path | Main function/class | Status | Dependencies | Notes |
|---|---|---|---|---|---|
| Model loading | `src/models/load_model.py` | `load_model`, `generate_text`, `choose_device` | Working | torch, transformers | No revision pin. FP16 default. Prompt right-truncation bug. |
| Eval I/O and normalisation | `src/evaluation/common.py` | `load_records`, `normalize_answer`, `extract_qa_fields` | Working, with bug | — | Picks English `answers` for XorQA. |
| Translation eval | `src/evaluation/translation.py` | `evaluate_direction` | Working | sacrebleu | First 100 rows. BLEU-13a and chrF++. |
| QA eval | `src/evaluation/qa.py` | `score_prediction`, `token_f1` | Buggy | common, load_model | XorQA refs wrong; truncation; no prefix or digit normalisation. |
| Summarisation eval | `src/evaluation/summarization.py` | `rouge_l_f1` | Working (weak metric) | — | Whitespace ROUGE-L. |
| LM diagnostics | `src/evaluation/perplexity.py` | `evaluate_texts` | Working | torch | No bpb. |
| Run metadata | `src/evaluation/save_metadata.py` | `main` | Partial | — | Hashes null; not tied to runs. |
| Samanantar download | `scripts/data/download_samanantar.py` | `download_language` | Working | datasets | Streaming shuffle; no revision. |
| Samanantar prep | `scripts/data/prepare_samanantar.py` | `process_language`, `assign_split` | Working | — | Re-running undoes the leakage exclusion. |
| Leakage audit | `scripts/data/check_leakage.py` | `main`, `copy_filtered_training` | Working, limited | — | EN-only, train-only, FLORES devtest only. |
| Phase 2 validator | `scripts/data/validate_phase2.py` | `audit_*` | Working | — | Structural checks only. |
| Aligned FLORES | `src/analysis/aligned_data.py` | `load_aligned_flores` | Working | common | 3-way alignment asserted. |
| Gradient extraction | `src/analysis/extract_gradients.py` | `calculate_batch_gradient`, `flatten_gradients` | Runs; **methodologically flawed** | peft | B = 0 at init; truncation; fixed output dir. |
| Gradient similarity | `src/analysis/gradient_similarity.py` | `cosine_similarity`, `bootstrap_mean_ci` | Working | numpy, pandas | Single-seed input path. |
| Representations | `src/analysis/extract_representations.py` | `mean_pool`, `extract_language_representations` | Working | torch | FP32 pooling fix; FP16 model. |
| CKA | `src/analysis/compute_cka.py` | `linear_cka` | **Broken (`TypeError` in `main`)** | numpy | Formula correct; validators unused. |
| Phase 4 validation | `src/analysis/validate_phase4.py` | `check_*` | Working, inconsistent | numpy, pandas | Mixes seed 2026 npz with seed 42 CSV. |
| Plots | `src/visualization/phase4_plots.py` | `plot_*` | Working (not executed) | matplotlib | Reads CSV and npy. |
| Tests | `tests/test_cka.py`, `tests/test_phase4_numerics.py` | unittest | Partly failing (inferred) | — | Need `PYTHONPATH=src`. |
| Fine-tuning | n/a | n/a | **Not implemented** | — | — |
| PCGrad | n/a | n/a | **Not implemented** | — | — |

---

## 15. Bugs, Risks, and Methodological Weaknesses

### Critical (could invalidate conclusions)
1. **LoRA-init gradient degeneracy** (`extract_gradients.py:205-226`, artifacts in §7.3 C1–C2). Half the vector is zero, and the rest is a random rank-4 projection that depends on the seed. Same-language cross-seed cosine can be negative (−0.24).
2. **Truncation asymmetry in gradient extraction** (`max_length=96`). 64–77% of HI and BN sentences are truncated versus 0% of EN.
3. **Phase 4 objective and parameter space ≠ any Phase 5 plan.** Monolingual FLORES LM loss, last-layer rank-4 q/v, at init.
4. **XorQA baseline uses English references** for target-language answers (`common.py:186-195`). The reported EM/F1 are invalid.
5. **XQuAD prompt truncation removes the question** for 5/20 examples per language (`load_model.py:83-88`).

### High (fix before final experiments)
6. `compute_cka.py` `main()` raises `TypeError` (lines 42 vs 169-174). Code and artifacts are out of sync, and `test_phase4_numerics.py` would partly fail.
7. Phase 4 gradient artifacts are inconsistent across seeds (summary/CSV/plot = seed 42; npz/metadata = seed 2026). `validate_phase4.py` checks one of each.
8. No model or dataset revision pinning, and every commit hash in metadata is `null`.
9. FP16 inference and backprop on a BF16-native model. Overflow occurred once already and is only detected, not prevented.
10. Per-token perplexity is reported across languages with 4–5× different tokenizer fertility. Bits-per-byte or per-character is needed.
11. Tiny evaluation samples: n = 20 (QA, summarisation), n = 100 (translation), first-N rather than random, no CIs.
12. Leakage audit gaps: FLORES dev (used for all baselines and analysis) isn't checked against training, and neither are the HI/BN target sides or the validation/test splits. The exclusion record was overwritten, and re-running `prepare_samanantar.py` would reintroduce the excluded row.
13. CKA is dominated by massive-activation outlier dimensions (91.5% of variance in one feature at layer 18). Biased CKA at n = 128 ≪ d = 2560 with no permutation baseline or debiasing in code.

### Medium
14. No EN QA or summarisation baselines, and no EN training condition in the data.
15. Mean pooling across 4–5× different token counts (a length and tokenisation confound in CKA). Last-layer CKA is post-final-norm.
16. Gradient seeds don't control MPS RNG or determinism flags. Only adapter init varies, and data order is fixed, so "multi-seed" doesn't sample data variability.
17. Whitespace ROUGE-L, BLEU-13a on Indic scripts, and no COMET.
18. `configs/phase3.yaml` is unused, so config and code can drift (e.g. `max_examples: 100` vs actual n = 20).
19. Output paths are hard-coded and relative to the CWD, so re-running overwrites results silently (gradients, similarity, CKA, Phase 3 metrics).

### Low
20. No README, run instructions, `PYTHONPATH` documentation, or package setup. `inspect_datasets.py` needs a different working directory.
21. Not a git repository. `.gitignore` names `.venv/`, but the env is `venv/`.
22. Stale `__pycache__` directories (Python 3.14 bytecode) sit in the tree. `mlx` is installed but unused.
23. `run_metadata.json` was generated separately from the evaluation runs.

---

## 16. Missing Components

- Version control (git), README and run instructions, environment spec (`pyproject`/conda), and a single config system.
- Model and dataset revision pinning; per-run metadata (CLI args, git SHA, data hashes, timestamps).
- Checksums for `data/processed/*`. An immutable exclusion list applied inside the preparation pipeline.
- Leakage checks for FLORES dev, target-side text, and validation/test splits. Near-duplicate detection.
- EN-language training condition and EN evaluation tasks; FLORES-devtest per-language LM/bpb evaluator.
- Tokenizer-independent metrics (bits-per-byte or per-char); COMET; Indic-aware ROUGE.
- Correct gradient extraction for the actual trainable parameter space (non-zero LoRA B, or base-weight gradients); per-layer and per-module similarity; cross-seed aggregation.
- Debiased CKA, permutation baselines, bootstrap CIs over examples, and outlier-dimension analysis.
- **Entire Phase 5:** data mixing and token budgeting, LoRA SFT loop, checkpointing, validation loss, logging, multi-seed runs, transfer-matrix evaluation, statistical tests.
- **Entire Phase 6:** PCGrad loop, conflict logging, matched baselines.
- Test runner configuration (pytest or `python -m unittest` with `PYTHONPATH`), CI, and saved test results.

---

## 17. Recommended Next Steps (prioritised; no code written)

**1. Freeze provenance before changing anything**
- **What:** `git init` and commit the current state (excluding `venv/`, data and results; fix `.gitignore` to `venv/`). Pin the model revision (`1cfa9a72…` if confirmed) and the dataset revisions. Make every script write a run manifest (args, revision, package versions, data SHA-256, timestamp) next to its outputs.
- **Why:** none of the current results can be tied to code versions.
- **Files:** `src/models/load_model.py`, `src/evaluation/save_metadata.py`, all `main()`s.
- **Missing:** a shared `src/utils/run_manifest.py`.
- **Depends on:** nothing.
- **Validate:** every result directory contains a manifest with non-null hashes.

**2. Repair Phase 4 code/artifact consistency**
- **What:** fix the `compute_cka.py` signature mismatch (`context`), reconcile `linear_cka` with `tests/test_phase4_numerics.py`, and add a `--output-dir` and seed-specific paths to `extract_gradients.py` and `gradient_similarity.py`. Regenerate the summary, CSV and plots per seed, and make `validate_phase4.py` check that the summary matches the npz (store the npz hash in the summary).
- **Why:** the current script crashes and the results mix seeds.
- **Files:** `src/analysis/compute_cka.py`, `gradient_similarity.py`, `validate_phase4.py`, `phase4_plots.py`, `tests/*`.
- **Depends on:** 1.
- **Validate:** `PYTHONPATH=src python -m unittest discover tests` all green, and re-running CKA reproduces the stored matrices to 1e-12.

**3. Redesign gradient measurement**
- **What:**
  - Measure gradients in the **same parameter space and objective as Phase 5**. Either use base-weight gradients for the targeted modules, or measure LoRA gradients after a short warm-up or with non-zero B.
  - Cover all layers, or a principled subset, with per-layer and per-module cosines.
  - Use BF16 or FP32.
  - Set `max_length` so 0% of sentences are truncated (≥ 352 for this FLORES subset), or match token budgets explicitly.
  - Use more sentences (all 997 FLORES-dev rows) and per-example gradients to measure conflict frequency.
  - Aggregate across ≥ 3 seeds and data subsamples.
- **Why:** findings C1–C4.
- **Files:** `src/analysis/extract_gradients.py`.
- **Missing:** a per-layer similarity module.
- **Depends on:** 2 and 7 (objective defined).
- **Validate:** no structurally zero blocks, same-language cross-seed cosine ≈ 1 (or quantified), a truncation report showing 0%, and a gradient-check unit test against `torch.autograd` on a tiny model.

**4. Strengthen CKA**
- **What:** add debiased linear CKA, a permutation-null baseline per layer, bootstrap CIs over sentences, and an analysis with massive-activation dimensions removed or standardised. Use BF16 or FP32 extraction and n ≥ 500.
- **Why:** outlier-dimension dominance and small-n bias.
- **Files:** `compute_cka.py`, `extract_representations.py`.
- **Depends on:** 2.
- **Validate:** unit tests for invariances (orthogonal rotation, isotropic scaling), the null distribution ≈ 0 for debiased CKA, and results stable across bootstrap resamples.

**5. Fix Phase 3 evaluation bugs and rerun at adequate n**
- **What:**
  - XorQA: score against `translated_answers`, or prompt for English and score `answers`.
  - Truncate the passage, never the template.
  - Strip answer prefixes and normalise native digits.
  - Use full dev sets or a fixed random sample of ≥ 200 with CIs.
  - Make ROUGE Indic-aware.
  - Add bits-per-byte to `perplexity.py`.
  - Optionally add COMET.
- **Why:** findings 4, 5, 10 and 11.
- **Files:** `common.py`, `qa.py`, `load_model.py`, `summarization.py`, `perplexity.py`.
- **Depends on:** 1.
- **Validate:** no prompt exceeds the limit post-construction (log it), XorQA EM > 0 on obvious matches, and bpb is reported.

**6. Harden the data pipeline and leakage checks**
- **What:**
  - Move the exclusion list into a versioned file consumed by `prepare_samanantar.py`.
  - Extend `check_leakage.py` to FLORES dev, the HI/BN target sides, and the validation/test splits, and add near-duplicate (n-gram/MinHash) checks.
  - Checksum the processed splits.
  - Never overwrite earlier leakage reports (timestamped directories).
- **Why:** finding 12.
- **Files:** `scripts/data/*`, `data/manifests/*`.
- **Depends on:** 1.
- **Validate:** re-running prepare plus check is idempotent, and the manifest hashes match.

**7. Specify the Phase 5 experimental design in a written config**
- **What:**
  - Define the training objective (e.g. translation SFT with chat template).
  - Define what "EN-only" means. One option: EN→EN paraphrase or monolingual EN from a licensed corpus. Another: drop EN as a condition and use EN→HI and EN→BN.
  - Fix the token budget per condition (total tokens and per-language tokens) and the steps.
  - Fix the eval suite per language, including an EN column: FLORES-devtest per-language bpb plus X→EN and EN→X chrF++.
  - Choose seeds (≥ 3).
- **Why:** current data can't support the 4×3 design (§11.3).
- **Files:** a new `configs/phase5.yaml` (missing).
- **Depends on:** 5 and 6.
- **Validate:** a design review checklist; a dry-run token counter showing matched budgets.

**8. Implement the LoRA fine-tuning pipeline**
- **What:** a config-driven trainer with language-tagged data loaders, a token-budget sampler, LoRA (rank, α, targets, layers from config), BF16, seeding (including MPS), periodic validation loss per language, adapter checkpointing and resume, and JSONL/CSV metric logging. Also log per-language gradient cosines *during training* so Phase 4 statistics can be linked to transfer.
- **Why:** Phase 5 core.
- **Files:** reuse `load_model.py` and `common.py`.
- **Missing:** `src/training/{data.py,train_lora.py}`.
- **Depends on:** 7.
- **Validate:**
  - Overfit a 32-example subset to near-zero loss.
  - Resuming from a checkpoint reproduces the loss curve.
  - The trainable-parameter report matches the config.

**9. Implement transfer-matrix evaluation and statistics**
- **What:** evaluate the base model and each adapter on the per-language eval suite. Compute Δ vs base per cell, mean ± CI across seeds, and paired bootstrap or permutation tests. Then run correlation analysis between gradient and CKA statistics and the transfer Δ.
- **Why:** answers the research question.
- **Missing:** `src/evaluation/transfer_matrix.py`, `src/analysis/stats.py`.
- **Depends on:** 5 and 8.
- **Validate:** the base-model row reproduces the Phase 3 numbers, and CIs are reported for every cell.

**10. Implement PCGrad with matched baselines**
- **What:** a per-step per-language gradient computation, randomised-order projection for 3 tasks, write-back before `optimizer.step()`, accumulation-aware logic, and logging of conflict rate, projection norms and cosines. Compare against equal-weight multilingual training on identical batches and token budgets.
- **Why:** Phase 6.
- **Missing:** `src/training/pcgrad.py`.
- **Depends on:** 8 and 9.
- **Validate:**
  - Unit test: projected gradients have non-negative pairwise dot products for 2 tasks.
  - The no-conflict case equals vanilla summation.
  - Logged conflict rate > 0 before claiming any PCGrad effect.

---

## 18. Reproducibility Checklist

| Item | Status | Evidence |
|---|---|---|
| Version control | ❌ Not a git repo | `git status` |
| Environment lock | ✅ pip freeze (phase3, phase4) | `requirements-phase*-lock.txt` |
| Python / torch / transformers recorded in results | ✅ Partly | `run_metadata.json`, `representations/metadata.json` |
| Model revision pinned | ❌ | `load_model.py:39-49`; metadata `null` |
| Dataset revisions pinned | ❌ | download scripts |
| Raw data checksums | ✅ (18 files, re-verified) | `data/manifests/checksums.sha256` |
| Processed data checksums | ❌ | — |
| Deterministic splits | ✅ hash-based | `prepare_samanantar.py:29-44` |
| Leakage audit reproducible and recorded | ⚠️ Partial (record overwritten) | §5.4 |
| Config files used by code | ❌ (`phase3.yaml` unused) | grep |
| CLI args saved per run | ❌ | — |
| Random seeds | ⚠️ Gradients only (no MPS seed, no determinism flags) | `extract_gradients.py:18-21` |
| Evaluation sample selection documented | ⚠️ first-N, n not recorded | §6 |
| Confidence intervals | ⚠️ Only gradient batch bootstrap (n = 8) | `gradient_similarity.py:45-75` |
| Multiple seeds | ⚠️ Gradients only, no aggregation | `results/phase4/gradients/seed_*` |
| Unit tests | ⚠️ 12 tests; 3 likely failing; no runner config | `tests/` |
| Results ↔ code consistency | ❌ (CKA code changed after results; gradient summary stale) | §9.2, §8.2 |
| Checkpoints / adapters | ❌ none exist | — |
| Run documentation | ❌ none | — |

---

## 19. Git Status and Read-Only Integrity Check

- **Git status at start:** `fatal: not a git repository (or any of the parent directories): .git`. The project isn't under version control.
- **Git status at end:** see the final line of this section. It's re-checked after writing this report.
- **Substitute integrity check:** because git wasn't available, I fingerprinted every non-`venv/` file by path, size and mtime (SHA-256 of the sorted `stat` listing) before the audit. The start fingerprint was `e8b61c70b2237bf7d3d03788c5a519ebbca7d523e47a418685282d36ab4195cb` over 141 files. The same fingerprint, excluding the new `reports/audits/` directory, is recomputed at the end.
- **Actions taken during the audit:**
  - Read-only shell commands: `ls`, `cat`, `head`, `wc`, `stat`, `du`, `diff`, `shasum` (including `shasum -c` on the manifest), `strings` on one `.pyc`, and `grep`.
  - In-memory Python reads of artifacts with `python -B`, run from outside the project with no imports from the project. No bytecode or temporary files were written.
  - No project script was executed, nothing was installed or downloaded, and no environment variables were changed persistently.
- **Only file created:** `reports/audits/BHASHAPROBE_CODEBASE_AUDIT.md`.

### Phase completion table

| Phase | Intended functionality | Actual implementation | Evidence | Status |
|---|---|---|---|---|
| 1 | Environment and model setup | venv (Py 3.14.6, torch 2.15, transformers 5.23, peft 0.22); `load_model` with device selection and FP16; Qwen3-4B cached | `venv/`, lock files, `src/models/load_model.py`, HF cache | **Implemented, validation incomplete** (no revision pin, no env docs, FP16 vs BF16 native) |
| 2 | Dataset preparation | Samanantar 10k/lang sampled, cleaned, hash-split; FLORES dev/devtest; IndicGenBench hi/bn; checksums; structural validation; partial leakage audit | `scripts/data/*`, `data/*`, `reports/data_quality/*` | **Implemented, validation incomplete** (leakage gaps, lost exclusion record, no EN-only data) |
| 3 | Baseline evaluation | Translation (n = 100), QA and summarisation (n = 20, HI/BN only), LM loss (n = 200) | `src/evaluation/*`, `results/phase3/*` | **Partially implemented** (XorQA invalid; XQuAD truncation; no EN tasks; no bpb; no CIs) |
| 4 | Gradients and representation geometry | LoRA-init gradients (layer 35 q/v, r = 4, 64 sents, 3 seeds) + cosine; mean-pooled CKA (128 sents, 37 layers) with FP16 fix | `src/analysis/*`, `results/phase4/*`, `tests/*` | **Implemented, validation incomplete** (CKA numbers correct but script broken; gradient method degenerate; seed-inconsistent artifacts) |
| 5 | Fine-tuning and transfer | None | grep, directory listing | **Not implemented** |
| 6 | PCGrad and final evaluation | None | grep | **Not implemented** |

**End-of-audit integrity result:**
- `git status` gives the same result as at the start: `fatal: not a git repository`. Unchanged.
- The path, size and mtime fingerprint of all non-`venv/` files (excluding `reports/audits/`) is `e8b61c70b2237bf7d3d03788c5a519ebbca7d523e47a418685282d36ab4195cb` over 141 files. That's **identical to the start**.
- No existing file is newer than this report.
- **No existing project file was created, modified, or deleted.** The only addition is `reports/audits/BHASHAPROBE_CODEBASE_AUDIT.md`.
