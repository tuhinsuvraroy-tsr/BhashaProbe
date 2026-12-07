# Phase 4 (repaired)

A repaired version of the Phase 4 gradient and CKA analysis, aligned with Phase 5.

**Original files are left untouched.** Outputs go only to `results/phase4_repaired/`. Every script refuses to:
- write into `results/phase3|4|5`, `data/`, `src/`, `scripts/phase5`, `reports/`, `backups/` or `audit_readonly/`
- overwrite an existing output folder

Outputs are built in a temporary staging folder and only moved into place once the run succeeds.

| Problem in the original Phase 4 | Repair |
|---|---|
| `lora_A` gradients were exactly zero, because gradients were measured at LoRA initialization where `B = 0` | A shared, balanced EN/HI/BN warm-up runs first. It uses the Phase 5 sampler, AdamW and learning-rate schedule (`--warmup-updates`, default 8 × 2,048 tokens). Alternatively, start from a trained Phase 5 adapter (`--init-adapter`). The script aborts if any `lora_B` is still zero. `--mode full` gives full-weight `q_proj`/`v_proj` gradients of the base model as an independent reference. |
| Hindi and Bengali truncated at 96 tokens | Phase 5 format (end-of-text token + sentence), maximum length 512. Over-length sentences are excluded, not truncated, and reported. |
| Unequal token counts across languages | Each language gets exactly `--block-tokens` predicted tokens per block (default 8 × 2,048). The last sentence of a block is cut at the budget; this is recorded in `blocks.jsonl`. |
| Gradient file and summary came from different seeds | One folder per run, `seed_<s>/`. `metadata.json` records the seed, model-state hash and SHA-256 of `gradients.npz`. The analysis refuses to run on any mismatch. |
| `compute_cka.py` `TypeError` (`context`) | `cka_lib.linear_cka(x, y, context=None)`, with input validation. |
| No CKA statistics | Bootstrap confidence intervals that resample whole FLORES articles; a permutation null with family-wise error control across layers; bias-corrected CKA; paired intervals for differences between language pairs. |
| LoRA setup differed from Phase 5 (rank 4, last layer) | Rank 8, alpha 16, dropout 0.05, `q_proj`+`v_proj` on all 36 layers, model revision `1cfa9a72…`. |

## Commands

Run these from the project root. `HF_HUB_OFFLINE=1` stops any download; the model is already cached.

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
PY=venv/bin/python; S=scripts/phase4_repaired

# 0. Tests (seconds; tiny random model, no download)
$PY -B -m unittest discover -s tests/phase4_repaired -p 'test_*.py'

# 1. Preflight (tokenizer only, writes nothing)
$PY -B $S/extract_gradients.py --mode lora --seed 42 --dry-run
$PY -B $S/extract_representations.py --dry-run

# 2. LoRA gradients after shared warm-up (about 20-30 min per seed on an M4)
for s in 42 123 2026; do $PY -B $S/extract_gradients.py --mode lora --seed $s; done

# 3. Full-weight reference, layers 0,9,18,27,35 (about 20-30 min per seed, ~2 GB extra RAM)
for s in 42 123 2026; do $PY -B $S/extract_gradients.py --mode full --seed $s; done

# 4. Per-run summaries and cross-seed aggregation (seconds)
for d in results/phase4_repaired/gradients/{lora_warmup,full_qv}/seed_*; do $PY -B $S/analyze_gradients.py --run-dir $d; done
$PY -B $S/aggregate_seeds.py --run-dirs results/phase4_repaired/gradients/lora_warmup/seed_{42,123,2026} --output-dir results/phase4_repaired/gradients/lora_warmup/aggregate_42_123_2026
$PY -B $S/aggregate_seeds.py --run-dirs results/phase4_repaired/gradients/full_qv/seed_{42,123,2026} --output-dir results/phase4_repaired/gradients/full_qv/aggregate_42_123_2026

# 5. Representations (997 FLORES-dev sentences x 3 languages; about 25 min, 1.1 GB) and CKA (~10 min CPU)
$PY -B $S/extract_representations.py
$PY -B $S/compute_cka.py --rep-dir results/phase4_repaired/representations/flores_dev_n997

# Optional: measure gradients at a trained Phase 5 adapter (during-training state)
$PY -B $S/extract_gradients.py --mode lora --seed 42 --run-name lora_at_multi_final \
    --init-adapter results/phase5/multi/seed_42/final_200093_tokens
```

## Limitations

- Gradients are measured with dropout disabled (`model.eval()`), whereas Phase 5 trained with dropout 0.05.
- The model runs in FP16 on Apple MPS, as in Phase 5. Gradients are accumulated in FP32 and similarities computed in float64.
- LoRA-space cosines depend on the LoRA starting weights. Use `aggregate_seeds.py` to see the cross-seed cosine for the same language, and compare against the full-weight reference.
- Permutation p-values assume FLORES sentences are interchangeable. Sentences from the same article aren't fully independent, so the p-values may be somewhat optimistic. Differences between language pairs are reported only as bootstrap intervals, with no correction for multiple comparisons.
