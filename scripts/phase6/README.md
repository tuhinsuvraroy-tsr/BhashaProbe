# Phase 6: Gradient Conflict Measurement and PCGrad

Results: [`reports/phase6/PHASE6_RESULTS.md`](../../reports/phase6/PHASE6_RESULTS.md) ·
Limitations: [`reports/phase6/PHASE6_LIMITATIONS.md`](../../reports/phase6/PHASE6_LIMITATIONS.md) ·
Per-run provenance: [`reports/phase6/PHASE6_RUN_MANIFEST.json`](../../reports/phase6/PHASE6_RUN_MANIFEST.json)

All commands run from the repository root with the project venv. They need the pinned Qwen3-4B weights in the local Hugging Face cache, and nothing is downloaded:

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
```

No script overwrites an existing output directory. Each one writes to a `*.staging-<pid>` directory and renames it when it finishes.

## Files

| File | Purpose |
|---|---|
| `measure_gradients.py`, `gradient_conflict_lib.py` | 6A: per-language gradients at a trained adapter, with cosine and layer-wise analysis |
| `pcgrad.py` | PCGrad projection (unchanged; SHA-256 `181f537c…`, checked in every run's metadata) |
| `train_pcgrad.py` | 6B: control and PCGrad multilingual LoRA training |
| `evaluate_pcgrad.py` | 6C: `evaluate` scores one adapter on FLORES devtest; `compare` runs the paired analysis |
| `build_run_manifest.py` | collects all run, evaluation and code provenance into `reports/phase6/PHASE6_RUN_MANIFEST.json` |
| `../../configs/phase6/pcgrad.yaml` | every 6B setting; anything that differs from Phase 5 is marked |

## 6A: gradient measurement

```bash
venv/bin/python -B scripts/phase6/measure_gradients.py --seed 42 --tokens-per-subset 8192 --subsets 3 \
    --max-length 512 --output-dir results/phase6/gradients --dry-run   # drop --dry-run to run (~22 h on the M4)
```

- **Adapter:** loads the Phase 5 multilingual seed-42 adapter (`--checkpoint` to change), in eval mode, with no optimiser.
- **Subsets:** draws 3 disjoint subsets of exactly 8,192 predicted tokens per language from the validation split.
- **Gradients:** computes token-weighted gradients at the same weights, verified by hashes before and after.
- **Outputs:** saves the flattened FP32 gradient vectors (`gradients_seed42_subset*.npz`), whole-model and per-module cosines (`gradient_metrics.csv`), per-layer metrics (`layerwise_gradient_metrics.csv`), and `gradient_summary.json` and `run_metadata.json`.

## 6B: how PCGrad and the control work

For each optimiser update, the script uses the exact Phase 5 multilingual data order, replayed without the model and checked against the Phase 5 logs:

1. Compute the token-weighted loss gradient separately for the EN, HI and BN examples of the update, all at the same LoRA weights. The LoRA state hash is checked before and after the three passes.
2. **PCGrad arm:** for each language `i`, take the other languages `j` in a seeded random order. If `g_i·g_j < 0`, replace `g_i ← g_i − (g_i·g_j / ‖g_j‖²) g_j`, where `g_j` is always the *original* gradient. The order seed is `seed × 1000003 + update`.
   **Control arm:** apply no projection, but log what PCGrad would have projected.
3. Combine the gradients weighted by tokens: `g = Σ_l (N_l/N) g_l`. With no projection this equals the Phase 5 mixed-batch gradient.
4. Clip to norm 1.0, take one AdamW step and advance the Phase 5 learning-rate schedule.

Control and PCGrad runs with the same seed share the starting weights, data order, dropout RNG and configuration. They are bit-identical until PCGrad first changes a gradient.

### Reproducing the six runs (~1.2–2.4 h each on an M4)

```bash
venv/bin/python -B scripts/phase6/train_pcgrad.py --method pcgrad --seed 42 --dry-run      # replay check, writes nothing
venv/bin/python -B scripts/phase6/train_pcgrad.py --method pcgrad --seed 42 --smoke-updates 2   # writes results/phase6/pcgrad/smoke/
for s in 42 123 2026; do for m in control pcgrad; do
  venv/bin/python -B scripts/phase6/train_pcgrad.py --method $m --seed $s
done; done
```

Each run writes `results/phase6/pcgrad/<method>/seed_<s>/`:
- the final adapter (`final_<tokens>_tokens/`),
- `update_plan.jsonl`,
- `update_log.jsonl`: per-update gradient norms, cosines, projections, learning rate and tokens,
- `training_log.jsonl`: validation at the start and at the Phase 5 checkpoints,
- `run_metadata.json`: config, hashes, versions and statistics.

### Evaluating and comparing (~19 min per adapter)

```bash
for s in 42 123 2026; do for m in control pcgrad; do
  venv/bin/python -B scripts/phase6/evaluate_pcgrad.py evaluate --method $m --seed $s
done; done
venv/bin/python -B scripts/phase6/evaluate_pcgrad.py compare
venv/bin/python -B scripts/phase6/build_run_manifest.py
```

- **Outputs:** `results/phase6/pcgrad/evaluation/<method>_seed<s>/` (per-sentence NLL, summary, metadata) and `results/phase6/pcgrad/evaluation/comparison/`.
- **What `compare` does:**
  - It refuses to compare runs that fail the fairness check: same starting weights, update plan, data, config, revision, step count and `pcgrad.py` hash.
  - It reports corpus BPB and mean per-sentence Δ with FLORES-article bootstrap intervals, plus the training dynamics.

## Tests

```bash
venv/bin/python -B -m pytest tests/test_pcgrad_training.py tests/phase6 -v
```

The tests use tiny random models and synthetic data. They check the projection maths, a literal transcription of the Phase 5 data order, unchanged weights during the per-language passes, exactly one optimiser step per update, the control gradient against a mixed batch, non-finite handling, and the comparison statistics. They do not validate the real experiments.

## Known limitations

See [`PHASE6_LIMITATIONS.md`](../../reports/phase6/PHASE6_LIMITATIONS.md). In short:
- three seeds, and a tiny effect (≈0.05% BPB);
- no matched-perturbation control;
- the projection is dominated by layer-0 `v_proj`;
- 6A measured one converged checkpoint;
- the runs recorded a git HEAD that did not contain this code, which was later committed as `b1473b6`;
- peak memory was not measured.
