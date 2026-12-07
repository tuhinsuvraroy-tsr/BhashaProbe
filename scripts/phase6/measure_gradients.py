#!/usr/bin/env python3
"""BhashaProbe Phase 6A: gradient-conflict measurement at a shared Phase 5 checkpoint.

Measures EN, HI and BN causal-LM gradients of the Phase 5 LoRA parameters
(r=8, alpha=16, q_proj+v_proj, all 36 layers) at ONE frozen checkpoint, on
three disjoint, token-matched subsets per language, and reports pairwise
cosines, dot products, norms, norm ratios and negative-cosine indicators for
the whole model, q_proj/v_proj, LoRA A/B and every layer x module.

Safety: no optimizer exists; trainable weights are hashed before/after every
language and compared bit-for-bit with the checkpoint file before and after
every subset; base weights are hashed at start and end; outputs are written to
a staging directory and moved into place only on success, and only if the
output directory is absent or empty.

Examples
--------
  # preflight only (tokenizer + checkpoint files; writes nothing)
  python -B scripts/phase6/measure_gradients.py --checkpoint <dir> --dry-run
  # load base + adapter and verify they match the checkpoint; no gradients
  python -B scripts/phase6/measure_gradients.py --checkpoint <dir> --check-load
  # full measurement
  python -B scripts/phase6/measure_gradients.py --checkpoint <dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "phase4_repaired"))

import gradient_conflict_lib as gc  # noqa: E402
from p4r_common import (MODEL_ID, MODEL_REVISION, _is_protected, device_and_dtype,  # noqa: E402
                        environment_info, git_info, load_base_model, load_tokenizer,
                        read_jsonl, seed_all, sha256_file, tokenize_texts, utc_now,
                        write_json)

# Chosen by the user on 2026-12-02 (the originally requested
# multi/seed_42/final_200007_tokens does not exist).
DEFAULT_CHECKPOINT = ROOT / "results/phase5/multi/seed_42/final_200093_tokens"
DEFAULT_CHECKPOINT_SEED = 42
DEFAULT_OUTPUT = ROOT / "results/phase6/gradients"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                    help="Phase 5 adapter directory (verified before use).")
    ap.add_argument("--expected-condition", default="multi")
    ap.add_argument("--expected-checkpoint-seed", type=int, default=DEFAULT_CHECKPOINT_SEED,
                    help="The checkpoint's run_metadata seed must equal this.")
    ap.add_argument("--seed", type=int, default=42, help="Subset-sampling seed (file names).")
    ap.add_argument("--subsets", type=int, default=3)
    ap.add_argument("--tokens-per-subset", type=int, default=8192)
    ap.add_argument("--budget-policy", choices=["exact", "whole"], default="exact")
    ap.add_argument("--split", choices=["validation", "train"], default="validation",
                    help="validation is held out from Phase 5 training (default).")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"],
                    default="auto", help="Model dtype; auto = Phase 5 (fp16 on MPS).")
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--skip-base-hash", action="store_true",
                    help="Skip hashing the ~8 GB of frozen base weights at start/end.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check-load", action="store_true")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------
# Output handling: never overwrite
# ----------------------------------------------------------------------------
def output_status(target: Path):
    target = target.resolve()
    if _is_protected(target):
        return "protected"
    if not target.exists():
        return "absent"
    if target.is_dir() and not any(target.iterdir()):
        return "empty"
    return "non-empty"


def open_staging(target: Path) -> Path:
    status = output_status(target)
    if status not in ("absent", "empty"):
        raise FileExistsError(f"Refusing to write: output directory {target} is {status}.")
    staging = target.resolve().parent / f"{target.name}.staging-{os.getpid()}"
    if staging.exists():
        raise FileExistsError(f"Stale staging directory: {staging}")
    staging.mkdir(parents=True)
    return staging


def finalize(staging: Path, target: Path) -> Path:
    target = target.resolve()
    status = output_status(target)
    if status == "empty":
        target.rmdir()  # only succeeds when the directory is empty
    elif status != "absent":
        raise FileExistsError(f"Output directory {target} became {status}; results kept in {staging}.")
    staging.rename(target)
    return target


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_language_examples(split, lang, tokenizer, max_length):
    path = ROOT / "data/processed/phase5" / split / f"{lang}.jsonl"
    rows = read_jsonl(path)
    examples, stats = tokenize_texts([r["text"] for r in rows], tokenizer, max_length, "exclude")
    for ex in examples:
        row = rows[ex["index"]]
        ex["example_id"] = f"{split}/{lang}.jsonl:{ex['index']}:{row.get('source_id', '')}"
        ex["source_id"] = row.get("source_id")
    return examples, stats, path


def content_overlap(subsets):
    """Shared Samanantar source_ids between languages within a subset
    (translations of the same sentence)."""
    out = []
    for s in range(len(subsets["en"])):
        ids = {l: {i.get("source_id") for i in subsets[l][s]} for l in gc.LANGS}
        out.append({f"{a}_{b}": len(ids[a] & ids[b]) for a, b in gc.PAIRS})
    return out


def write_csv(path, rows):
    keys = list(rows[0])
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def build_summary(rows, within_rows, layer_agg, layer_rows, info_by_subset, zero_report,
                  n_subsets):
    summary = {"between_languages": {}, "within_language_baseline": {},
               "layerwise_overview": {}, "loss": {}, "zero_gradient_tensors": zero_report}
    for scope in gc.SCOPES:
        summary["between_languages"][scope] = {}
        for a, b in gc.PAIRS:
            rs = [r for r in rows if r["scope"] == scope and r["pair"] == f"{a}_{b}"]
            neg = [r["negative_cosine"] for r in rs if r["negative_cosine"] is not None]
            summary["between_languages"][scope][f"{a}_{b}"] = {
                "cosine": gc.describe([r["cosine"] for r in rs]),
                "cosine_per_subset": [r["cosine"] for r in sorted(rs, key=lambda r: r["subset"])],
                "dot": gc.describe([r["dot"] for r in rs]),
                f"norm_{a}": gc.describe([r["norm_a"] for r in rs]),
                f"norm_{b}": gc.describe([r["norm_b"] for r in rs]),
                "norm_ratio_a_over_b": gc.describe([r["norm_ratio_a_over_b"] for r in rs]),
                "negative_cosine_fraction": (sum(neg) / len(neg)) if neg else None,
            }
        summary["within_language_baseline"][scope] = {
            lang: gc.describe([r["cosine"] for r in within_rows
                               if r["scope"] == scope and r["pair"] == f"{lang}_{lang}"])
            for lang in gc.LANGS}
    for a, b in gc.PAIRS:
        pair = f"{a}_{b}"
        for module in ("q_proj", "v_proj"):
            agg = [r for r in layer_agg if r["pair"] == pair and r["module"] == module]
            per = [r for r in layer_rows if r["pair"] == pair and r["module"] == module]
            defined = [r["negative_cosine"] for r in per if r["negative_cosine"] is not None]
            means = [r["cosine_mean"] for r in agg]
            summary["layerwise_overview"][f"{pair}/{module}"] = {
                "layers": len(agg),
                "unit_negative_fraction_over_layers_and_subsets":
                    (sum(defined) / len(defined)) if defined else None,
                "layers_negative_in_all_subsets":
                    [r["layer"] for r in agg if r["negative_cosine_fraction"] == 1.0],
                "layers_negative_in_any_subset":
                    [r["layer"] for r in agg if (r["negative_cosine_fraction"] or 0) > 0],
                "mean_cosine_by_layer": means,
                "lowest_mean_cosine": (min(means) if means else None),
                "lowest_mean_cosine_layer": (agg[int(np.nanargmin(means))]["layer"]
                                             if means else None),
            }
    for lang in gc.LANGS:
        summary["loss"][lang] = gc.describe(
            [info_by_subset[s][lang]["mean_nll_per_token"] for s in range(n_subsets)])
    summary["notes"] = [
        "Cosines are descriptive. With 3 subsets, across-subset SD/min/max describe "
        "sampling variability; no significance test is performed.",
        "within_language_baseline is the cosine between disjoint subsets of the SAME "
        "language: a between-language cosine near this value is not evidence of a "
        "language-specific direction.",
        "A negative cosine at a single checkpoint shows instantaneous conflict at that "
        "state; it does not by itself show harmful transfer or that PCGrad will help.",
        "Measured in eval mode (LoRA dropout disabled), whereas Phase 5 trained with dropout.",
    ]
    return summary


# ----------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    seed_all(args.seed)
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(MODEL_ID, revision=args.revision,
                                     local_files_only=not args.allow_download)
    shapes = gc.expected_lora_shapes(cfg.hidden_size, cfg.num_attention_heads,
                                     cfg.num_key_value_heads, cfg.head_dim)
    ckpt_report = gc.verify_checkpoint_files(
        args.checkpoint, cfg.num_hidden_layers, shapes, expected_revision=args.revision,
        expected_condition=args.expected_condition,
        expected_seed=args.expected_checkpoint_seed)
    ckpt_seed = ckpt_report["phase5_run_metadata"].get("seed")

    tokenizer = load_tokenizer(args.revision, args.allow_download)
    pools, tok_stats, data_files, subsets = {}, {}, {}, {}
    for li, lang in enumerate(gc.LANGS):
        pools[lang], tok_stats[lang], path = load_language_examples(
            args.split, lang, tokenizer, args.max_length)
        data_files[str(path)] = sha256_file(path)
        subsets[lang] = gc.build_subsets(pools[lang], args.subsets, args.tokens_per_subset,
                                         args.seed, li, args.budget_policy)
    subset_info = {lang: [gc.subset_record(s) for s in subsets[lang]] for lang in gc.LANGS}
    overlap = content_overlap(subsets)
    out_status = output_status(args.output_dir)

    preflight = {
        "checkpoint": ckpt_report["path"], "checkpoint_training_seed": ckpt_seed,
        "checkpoint_tokens": ckpt_report["phase5_run_metadata"].get("tokens_consumed"),
        "adapter_tensors": ckpt_report["tensor_count"],
        "adapter_values": ckpt_report["value_count"], "adapter_dtypes": ckpt_report["dtypes"],
        "subset_seed": args.seed, "split": args.split,
        "tokenization": tok_stats,
        "subsets": {l: [{k: v for k, v in s.items() if "ids" not in k} for s in subset_info[l]]
                    for l in gc.LANGS},
        "translation_pairs_shared_between_languages_per_subset": overlap,
        "output_dir": str(args.output_dir.resolve()), "output_dir_status": out_status,
    }
    if ckpt_seed != args.seed:
        preflight["warning"] = (f"Checkpoint training seed {ckpt_seed} differs from subset "
                                f"seed {args.seed} used in output file names.")
    print("PREFLIGHT:")
    print(json.dumps(preflight, indent=2, ensure_ascii=False))
    if out_status not in ("absent", "empty") and not args.check_load:
        raise FileExistsError(f"Output directory {args.output_dir} is {out_status}; "
                              "refusing to overwrite.")
    if args.dry_run:
        print("Dry run complete: no model loaded, nothing written.")
        return 0

    from peft import PeftModel

    device, dtype = device_and_dtype(args.dtype)
    base = load_base_model(dtype, device, args.revision, args.allow_download)
    model = PeftModel.from_pretrained(base, str(args.checkpoint.resolve()), is_trainable=True)
    model.eval()
    named = gc.trainable_lora_params(model)
    names, pshapes, offsets = gc.param_layout(named)
    if len(names) != ckpt_report["tensor_count"] or int(offsets[-1]) != ckpt_report["value_count"]:
        raise gc.CheckpointError("Loaded trainable parameters do not match the checkpoint.")
    n_checked = gc.assert_model_matches_checkpoint(model, args.checkpoint)
    adapter_dtypes = sorted({str(p.dtype) for _, p in named})
    base_hash_start = None if args.skip_base_hash else gc.tensor_hash(gc.frozen_params(model))
    load_report = {"device": str(device), "model_dtype": str(dtype),
                   "adapter_param_dtypes": adapter_dtypes,
                   "trainable_tensors": len(names), "trainable_values": int(offsets[-1]),
                   "frozen_tensors": len(gc.frozen_params(model)),
                   "tensors_equal_to_checkpoint": n_checked,
                   "lora_state_hash": gc.tensor_hash(named),
                   "base_weights_hash_start": base_hash_start}
    print("LOAD CHECK:", json.dumps(load_report, indent=2))
    if args.check_load:
        print("Check-load complete: no gradients computed, nothing written.")
        return 0

    staging = open_staging(args.output_dir)
    try:
        rows, layer_rows, grads_by_subset, info_by_subset = [], [], [], []
        zero_report, artifacts, timings = {}, {}, []
        for s in range(args.subsets):
            ts = time.time()
            grads, info, state_hash = gc.measure_subset(
                model, named, {l: subsets[l][s] for l in gc.LANGS}, args.checkpoint)
            for lang in gc.LANGS:
                zeros = gc.zero_norm_tensors(grads[lang], names, offsets)
                if zeros:
                    zero_report[f"subset{s}/{lang}"] = zeros
                for part in ("lora_A", "lora_B"):
                    idx = gc.scope_indices(names, offsets, gc.SCOPES[part])
                    if not np.any(grads[lang][idx]):
                        raise gc.CheckpointError(
                            f"Degenerate gradient: all {part} gradients are zero "
                            f"(subset {s}, {lang}).")
                if info[lang]["missing"]:
                    zero_report[f"subset{s}/{lang}/missing_grad_examples"] = info[lang]["missing"]
            fname = f"gradients_seed{args.seed}_subset{s}.npz"
            np.savez_compressed(
                staging / fname,
                **{f"grad_{l}": grads[l] for l in gc.LANGS},
                param_names=np.array(names), param_shapes=np.array([json.dumps(x) for x in pshapes]),
                param_offsets=offsets, languages=np.array(gc.LANGS),
                seed=np.array(args.seed), subset=np.array(s),
                predicted_tokens=np.array([info[l]["predicted_tokens"] for l in gc.LANGS]),
                mean_nll_per_token=np.array([info[l]["mean_nll_per_token"] for l in gc.LANGS]),
                lora_state_hash=np.array(state_hash),
                checkpoint=np.array(str(args.checkpoint.resolve())),
                adapter_sha256=np.array(ckpt_report["adapter_sha256"]),
                model_revision=np.array(args.revision),
                example_ids=np.array(json.dumps({l: subset_info[l][s]["example_ids"]
                                                 for l in gc.LANGS})))
            artifacts[fname] = {"sha256": sha256_file(staging / fname)}
            r, lr = gc.subset_metrics(grads, names, offsets, s)
            rows += r
            layer_rows += lr
            grads_by_subset.append(grads)
            info_by_subset.append({l: {k: v for k, v in info[l].items()} for l in gc.LANGS})
            timings.append(time.time() - ts)
            whole = {x["pair"]: round(x["cosine"], 4) for x in r if x["scope"] == "all"}
            print(f"subset {s}: whole-model cosine {whole} ({timings[-1]:.0f}s)")

        within = gc.within_language_rows(grads_by_subset, names, offsets)
        layer_agg = gc.aggregate_layer_rows(layer_rows, args.subsets)
        gc.assert_model_matches_checkpoint(model, args.checkpoint)
        base_hash_end = None if args.skip_base_hash else gc.tensor_hash(gc.frozen_params(model))
        if base_hash_start is not None and base_hash_end != base_hash_start:
            raise gc.StateChangedError("Frozen base weights changed during measurement.")

        write_csv(staging / "gradient_metrics.csv", rows + within)
        write_csv(staging / "layerwise_gradient_metrics.csv", layer_agg)
        summary = build_summary(rows, within, layer_agg, layer_rows, info_by_subset,
                                zero_report, args.subsets)
        summary.update({"checkpoint": ckpt_report["path"], "checkpoint_training_seed": ckpt_seed,
                        "subset_seed": args.seed, "subsets": args.subsets,
                        "tokens_per_subset": args.tokens_per_subset,
                        "trainable_values": int(offsets[-1])})
        write_json(staging / "gradient_summary.json", summary)
        for f in ("gradient_metrics.csv", "layerwise_gradient_metrics.csv",
                  "gradient_summary.json"):
            artifacts[f] = {"sha256": sha256_file(staging / f)}

        metadata = {
            "phase": "6A gradient conflict", "created_utc": utc_now(),
            "elapsed_seconds": time.time() - t0, "subset_seconds": timings, "argv": sys.argv,
            "model_id": MODEL_ID, "model_revision": args.revision,
            "checkpoint": ckpt_report, "load": load_report,
            "base_weights_hash_end": base_hash_end,
            "weights_unchanged": True, "optimizer_created": False,
            "objective": "Phase 5 causal LM: [EOS]+text, EOS position never a target, "
                         "no terminal EOS; per-sentence mean NLL; token-weighted mean over "
                         "sentences",
            "model_mode": "eval (LoRA dropout disabled)",
            "gradient_vectors": "float32, flattened in parameter order (param_offsets)",
            "similarity_arithmetic": "float64 accumulation over float32 vectors",
            "subset_seed": args.seed, "subsets": args.subsets,
            "tokens_per_subset": args.tokens_per_subset, "budget_policy": args.budget_policy,
            "split": args.split, "max_length": args.max_length,
            "over_length_policy": "excluded and reported (never truncated)",
            "data_files": data_files, "tokenization": tok_stats,
            "subset_details": subset_info,
            "translation_pairs_shared_between_languages_per_subset": overlap,
            "per_subset_language_info": info_by_subset,
            "parameter_names": names, "parameter_shapes": pshapes,
            "environment": environment_info(), "git": git_info(), "artifacts": artifacts,
        }
        write_json(staging / "run_metadata.json", metadata)
        out = finalize(staging, args.output_dir)
    except BaseException:
        print(f"Run failed; partial outputs left in {staging} for inspection.", file=sys.stderr)
        raise
    print(json.dumps({k: {p: v["cosine"] for p, v in d.items()}
                      for k, d in summary["between_languages"].items() if k == "all"}, indent=2))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
