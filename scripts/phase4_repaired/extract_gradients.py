#!/usr/bin/env python3
"""Repaired Phase 4 gradient extraction (does not touch results/phase4).

Modes
-----
lora : Phase 5 LoRA (r=8, alpha=16, dropout=0.05, q_proj+v_proj, all layers).
       Starts from a fresh LoRA + shared multilingual warm-up (default), or
       from a trained Phase 5 adapter (--init-adapter).  Measurement happens
       from one frozen state for all languages.
full : Full-weight q_proj/v_proj gradients of the base model (no LoRA) for
       the selected layers; an independent reference that does not depend on
       LoRA initialisation.

Objective: Phase 5 causal-LM loss on [EOS] + sentence, max_length 512,
mean per predicted token.  Measurement uses model.eval() (dropout disabled).

Outputs (one directory per run, never overwritten):
  <output-root>/<run-name>/seed_<seed>/
      gradients.npz   Gram matrices per tensor (per block and aggregate),
                      parameter names/shapes, seed, token counts, optional raw
                      aggregate gradients
      metadata.json   config, seed, revision, state hash, shapes, token
                      accounting, warm-up log, environment, artifact SHA-256
      blocks.jsonl    exactly which sentences/tokens each block used
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from p4r_common import (DEFAULT_OUTPUT_ROOT, LANGS, LORA_ALPHA, LORA_DROPOUT, LORA_RANK,
                        LORA_TARGETS, MODEL_ID, MODEL_REVISION, PHASE5_LR,
                        PHASE5_MAX_LENGTH, PHASE5_STREAM_SEED_STRIDE,
                        PHASE5_TOKENS_PER_UPDATE, PHASE5_WEIGHT_DECAY, abandon_output_dir,
                        device_and_dtype, environment_info, finalize_output_dir,
                        git_info, load_base_model, load_flores_aligned, load_phase5_split,
                        load_tokenizer, new_output_dir, norm_text, phase5_lora_config,
                        print_json, seed_all, sha256_file, tokenize_texts, utc_now,
                        write_json)
import gradients_lib as gl

DEFAULT_FULL_LAYERS = "0,9,18,27,35"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["lora", "full"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-name", default=None,
                    help="Directory label (default: lora_warmup / lora_adapter / full_qv).")
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT / "gradients")
    ap.add_argument("--measure-source", choices=["phase5_validation", "flores_dev"],
                    default="phase5_validation")
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--block-tokens", type=int, default=PHASE5_TOKENS_PER_UPDATE,
                    help="Predicted tokens per language per block (equal for all languages).")
    ap.add_argument("--max-length", type=int, default=PHASE5_MAX_LENGTH)
    ap.add_argument("--measure-truncation", choices=["exclude", "truncate"], default="exclude",
                    help="Over-length measurement sentences are excluded (default) and reported.")
    # LoRA state
    ap.add_argument("--init-adapter", type=Path, default=None,
                    help="Measure at a trained Phase 5 adapter instead of a fresh LoRA.")
    ap.add_argument("--warmup-updates", type=int, default=None,
                    help="Shared warm-up optimizer updates (default 8 for a fresh LoRA, "
                         "0 with --init-adapter).")
    ap.add_argument("--tokens-per-update", type=int, default=PHASE5_TOKENS_PER_UPDATE)
    ap.add_argument("--learning-rate", type=float, default=PHASE5_LR)
    ap.add_argument("--weight-decay", type=float, default=PHASE5_WEIGHT_DECAY)
    ap.add_argument("--schedule-total-updates", type=int, default=98,
                    help="Phase 5 200k-token runs: ceil(200000/2048)=98.")
    ap.add_argument("--schedule-warmup-updates", type=int, default=2)
    ap.add_argument("--no-gradient-checkpointing", action="store_true")
    # Full-weight reference
    ap.add_argument("--layers", default=DEFAULT_FULL_LAYERS,
                    help="Full mode: comma-separated layer indices or 'all' "
                         "(all 36 layers needs ~11 GB extra RAM).")
    # Misc
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"],
                    default="auto", help="auto = Phase 5 choice (fp16 on MPS).")
    ap.add_argument("--save-raw", choices=["auto", "yes", "no"], default="auto",
                    help="Save raw aggregate gradients (auto: yes for lora, no for full).")
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="Tokenize and build blocks only; no model, no outputs.")
    args = ap.parse_args(argv)
    if args.mode == "full" and args.init_adapter:
        ap.error("--init-adapter is only valid with --mode lora")
    if args.warmup_updates is None:
        args.warmup_updates = 0 if (args.init_adapter or args.mode == "full") else 8
    if args.mode == "full" and args.warmup_updates:
        ap.error("Full-weight mode measures the base model; warm-up is not applicable.")
    if args.run_name is None:
        args.run_name = ("full_qv" if args.mode == "full"
                         else "lora_adapter" if args.init_adapter else "lora_warmup")
    return args


def measurement_texts(source):
    if source == "phase5_validation":
        texts, files = {}, []
        for lang in LANGS:
            texts[lang], path = load_phase5_split("validation", lang)
            files.append(path)
        return texts, files
    rows, files = load_flores_aligned("dev")
    return {lang: [r[lang] for r in rows] for lang in LANGS}, files


def main(argv=None):
    args = parse_args(argv)
    seed_all(args.seed)
    t0 = time.time()
    tokenizer = load_tokenizer(args.revision, args.allow_download)

    # ---- measurement data: equal predicted-token blocks per language ----
    texts, measure_files = measurement_texts(args.measure_source)
    blocks, tok_stats = {}, {}
    for li, lang in enumerate(LANGS):
        examples, tok_stats[lang] = tokenize_texts(texts[lang], tokenizer, args.max_length,
                                                   args.measure_truncation)
        blocks[lang] = gl.build_blocks(examples, args.blocks, args.block_tokens,
                                       seed=args.seed * 7919 + li)

    # ---- warm-up data (Phase 5 training format, which truncates like Phase 5) ----
    warm_examples, warm_stats, warm_files = {}, {}, []
    if args.mode == "lora" and args.warmup_updates > 0:
        for lang in LANGS:
            tr_texts, path = load_phase5_split("train", lang)
            warm_files.append(path)
            overlap = {norm_text(t) for t in tr_texts} & {norm_text(t) for t in texts[lang]}
            if overlap:
                raise ValueError(f"{lang}: {len(overlap)} measurement sentences also occur "
                                 "in the warm-up data; measurement must be held out.")
            warm_examples[lang], warm_stats[lang] = tokenize_texts(
                tr_texts, tokenizer, args.max_length, "truncate")

    preflight = {
        "mode": args.mode, "seed": args.seed, "measure_source": args.measure_source,
        "blocks": args.blocks, "block_tokens_per_language": args.block_tokens,
        "measurement_tokenization": tok_stats,
        "measurement_blocks": {l: gl.block_stats(blocks[l]) for l in LANGS},
        "warmup_updates": args.warmup_updates,
        "warmup_tokenization": warm_stats or None,
    }
    print("PREFLIGHT:")
    print_json(preflight)
    if args.dry_run:
        print("Dry run: no model loaded, nothing written.")
        return 0

    final_dir = args.output_root / args.run_name / f"seed_{args.seed}"
    staging = new_output_dir(final_dir)
    try:
        device, dtype = device_and_dtype(args.dtype)
        model = load_base_model(dtype, device, args.revision, args.allow_download)
        warm_log, warm_summary, adapter_info = [], None, None

        if args.mode == "lora":
            if args.init_adapter:
                from peft import PeftModel
                adapter_dir = args.init_adapter.resolve()
                model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
                cfg = model.peft_config["default"]
                got = (cfg.r, cfg.lora_alpha, cfg.lora_dropout, set(cfg.target_modules))
                want = (LORA_RANK, LORA_ALPHA, LORA_DROPOUT, set(LORA_TARGETS))
                if got != want:
                    raise ValueError(f"Adapter config {got} differs from Phase 5 {want}.")
                adapter_info = {"path": str(adapter_dir),
                                "adapter_sha256": sha256_file(adapter_dir / "adapter_model.safetensors")}
                meta_path = adapter_dir / "run_metadata.json"
                if meta_path.exists():
                    adapter_info["phase5_run_metadata"] = json.loads(meta_path.read_text())
            else:
                from peft import get_peft_model
                model = get_peft_model(model, phase5_lora_config())
            if args.warmup_updates > 0:
                warm_summary = gl.warmup(
                    model, warm_examples, args.seed, args.warmup_updates,
                    args.tokens_per_update, args.learning_rate, args.weight_decay,
                    args.schedule_total_updates, args.schedule_warmup_updates,
                    gradient_checkpointing=not args.no_gradient_checkpointing,
                    stream_seed_stride=PHASE5_STREAM_SEED_STRIDE,
                    log=lambda r: (warm_log.append(r), print("warm-up", r)))
            gl.assert_lora_nondegenerate(model)
            named = gl.lora_named_params(model)
        else:
            layers = (list(range(model.config.num_hidden_layers)) if args.layers == "all"
                      else [int(x) for x in args.layers.split(",")])
            named = gl.select_full_weight_params(model, layers)

        model.eval()
        result = gl.run_measurement(model, named, blocks,
                                    log=lambda r: print("measure", r))
        gl.ensure_finite_positive_norms(result["grams_total"], result["names"])

        save_raw = args.save_raw == "yes" or (args.save_raw == "auto" and args.mode == "lora")
        arrays = {
            "seed": np.array(args.seed),
            "languages": np.array(LANGS),
            "param_names": np.array(result["names"]),
            "param_shapes": np.array([json.dumps(s) for s in result["shapes"]]),
            "grams_blocks": result["grams_blocks"],
            "grams_total": result["grams_total"],
            "block_tokens": result["tokens"],
            "state_hash": np.array(result["state_hash"]),
        }
        if save_raw:
            flat = gl.flatten_aggregate(result["aggregate"], result["names"])
            for lang in LANGS:
                arrays[f"aggregate_{lang}"] = flat[lang]
        np.savez_compressed(staging / "gradients.npz", **arrays)

        with open(staging / "blocks.jsonl", "w", encoding="utf-8") as f:
            for lang in LANGS:
                for b, block in enumerate(blocks[lang]):
                    for item in block:
                        f.write(json.dumps({"language": lang, "block": b,
                                            "source_index": item["index"],
                                            "predicted_tokens": item["n_pred"],
                                            "full_predicted_tokens": item["full_n_pred"],
                                            "cut_at_budget": item["cut"]}) + "\n")

        if warm_log:
            with open(staging / "warmup_log.jsonl", "w", encoding="utf-8") as f:
                for r in warm_log:
                    f.write(json.dumps(r) + "\n")

        numel = [int(np.prod(s)) for s in result["shapes"]]
        metadata = {
            "phase": "4_repaired", "created_utc": utc_now(),
            "elapsed_seconds": time.time() - t0, "argv": sys.argv,
            "seed": args.seed, "mode": args.mode, "run_name": args.run_name,
            "model_id": MODEL_ID, "model_revision": args.revision,
            "device": str(device), "model_dtype": str(dtype),
            "gradient_accumulation_dtype": "float32 (Gram matrices float64)",
            "objective": "causal LM, Phase 5 format [EOS]+text, EOS not scored, "
                         "mean NLL per predicted token",
            "measurement_model_mode": "eval (LoRA dropout disabled)",
            "max_length": args.max_length,
            "lora": ({"r": LORA_RANK, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT,
                      "target_modules": list(LORA_TARGETS), "all_layers": True}
                     if args.mode == "lora" else None),
            "init_adapter": adapter_info,
            "full_weight_layers": (sorted({gl.parse_param_name(n)["layer"]
                                           for n in result["names"]})
                                   if args.mode == "full" else None),
            "warmup": ({"updates": args.warmup_updates,
                        "tokens_per_update": args.tokens_per_update,
                        "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay,
                        "schedule": f"Phase 5 linear (total={args.schedule_total_updates}, "
                                    f"warmup={args.schedule_warmup_updates})",
                        "gradient_checkpointing": not args.no_gradient_checkpointing,
                        "sampler": "Phase 5 multilingual deficit sampler, stream seed "
                                   f"seed+i*{PHASE5_STREAM_SEED_STRIDE}",
                        "data": "data/processed/phase5/train (Phase 5 truncation policy)",
                        "summary": {k: v for k, v in (warm_summary or {}).items()
                                    if k != "per_update"}}
                       if warm_summary else None),
            "measurement": {
                "source": args.measure_source,
                "source_files": {str(p): sha256_file(p) for p in measure_files},
                "truncation_policy": args.measure_truncation,
                "tokenization": tok_stats,
                "blocks": args.blocks, "block_tokens_per_language": args.block_tokens,
                "block_stats": {l: gl.block_stats(blocks[l]) for l in LANGS},
                "block_sampling_seed": "seed*7919 + language_index",
                "held_out_from_warmup": bool(warm_examples) or None,
            },
            "warmup_source_files": {str(p): sha256_file(p) for p in warm_files} or None,
            "parameters": {"count_tensors": len(result["names"]),
                           "count_values": int(sum(numel)),
                           "names": result["names"], "shapes": result["shapes"]},
            "state_hash_sha256": result["state_hash"],
            "state_unchanged_during_measurement": True,
            "environment": environment_info(), "git": git_info(),
            "artifacts": {},
        }
        for name in ("gradients.npz", "blocks.jsonl", "warmup_log.jsonl"):
            if (staging / name).exists():
                metadata["artifacts"][name] = {"sha256": sha256_file(staging / name)}
        write_json(staging / "metadata.json", metadata)
        out = finalize_output_dir(staging, final_dir)
    except BaseException:
        abandon_output_dir(staging)
        raise
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
