#!/usr/bin/env python3
"""Repaired Phase 4 representation extraction for CKA (writes a new directory).

* Pinned revision, Phase 5 formatting ([EOS] + sentence, max_length 512).
* 3-way aligned FLORES-200 dev (EN/HI/BN); sentences whose formatted length
  exceeds max_length in ANY language are excluded for ALL languages (keeps
  alignment) and reported.  Nothing is truncated.
* Mean pooling over the sentence's text tokens in FP32; the leading EOS
  boundary marker is excluded by default (it is identical for every sentence
  and acts as an attention sink).
* All hidden states are saved: index 0 = embedding output, 1..L = decoder
  layers, last = after the final RMSNorm (Hugging Face convention).

* Optional ``--adapter-dir``: loads a Phase 5/6 PEFT LoRA adapter on top of
  the pinned base model (eval mode, so LoRA dropout is off), verifies its
  configuration and that every saved LoRA tensor was loaded exactly, and
  records its path, SHA-256, training condition and seed.  Without
  ``--adapter-dir`` the base-model behaviour is unchanged.

Output: <output-root>/<name>/{en,hi,bn}.npy (float32 [N, L+1, d]),
sentences.jsonl (alignment + document ids + token counts), metadata.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from p4r_common import (DEFAULT_OUTPUT_ROOT, LANGS, LORA_ALPHA, LORA_RANK, LORA_TARGETS,
                        MODEL_ID, MODEL_REVISION, PHASE5_MAX_LENGTH, abandon_output_dir, device_and_dtype,
                        environment_info, finalize_output_dir, format_phase5, git_info,
                        load_base_model, load_flores_aligned, load_tokenizer,
                        new_output_dir, print_json, sha256_file, utc_now, write_json)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev"], default="dev",
                    help="FLORES split (devtest is reserved for Phase 5 evaluation).")
    ap.add_argument("--limit", type=int, default=0, help="0 = all aligned sentences.")
    ap.add_argument("--max-length", type=int, default=PHASE5_MAX_LENGTH)
    ap.add_argument("--include-marker", action="store_true",
                    help="Include the EOS boundary-marker position in mean pooling.")
    ap.add_argument("--name", default=None, help="Output directory name.")
    ap.add_argument("--output-root", type=Path,
                    default=DEFAULT_OUTPUT_ROOT / "representations")
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"],
                    default="auto", help="Model dtype (auto = Phase 5: fp16 on MPS). "
                                         "Pooling is always FP32.")
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--adapter-dir", type=Path, default=None,
                    help="Optional PEFT LoRA adapter to load on top of the base model.")
    ap.add_argument("--condition", default=None,
                    help="Expected training condition of --adapter-dir (checked against "
                         "its run_metadata.json when present).")
    ap.add_argument("--seed", type=int, default=None,
                    help="Expected training seed of --adapter-dir (checked likewise).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.adapter_dir is None and (args.condition or args.seed is not None):
        ap.error("--condition/--seed describe an adapter; pass --adapter-dir as well.")
    if args.adapter_dir is not None and args.name is None:
        ap.error("--name is required with --adapter-dir (e.g. en/seed_42).")
    return args


class AdapterError(RuntimeError):
    """The adapter is missing, inconsistent or did not load exactly."""


def adapter_provenance(adapter_dir, condition=None, seed=None, revision=MODEL_REVISION,
                       expected_base=MODEL_ID):
    """Check an adapter directory before loading; return its provenance record."""
    adapter_dir = Path(adapter_dir)
    weights = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    for f in (weights, cfg_path):
        if not f.is_file():
            raise AdapterError(f"Adapter file missing: {f}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    problems = []
    if cfg.get("r") != LORA_RANK:
        problems.append(f"r={cfg.get('r')} (expected {LORA_RANK})")
    if cfg.get("lora_alpha") != LORA_ALPHA:
        problems.append(f"lora_alpha={cfg.get('lora_alpha')} (expected {LORA_ALPHA})")
    if sorted(cfg.get("target_modules") or []) != sorted(LORA_TARGETS):
        problems.append(f"target_modules={cfg.get('target_modules')}")
    if expected_base is not None and cfg.get("base_model_name_or_path") != expected_base:
        problems.append(f"base_model_name_or_path={cfg.get('base_model_name_or_path')}")
    meta = None
    meta_path = adapter_dir / "run_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if condition is not None and meta.get("condition", meta.get("method")) not in (None, condition):
            problems.append(f"condition {meta.get('condition', meta.get('method'))!r} != {condition!r}")
        if seed is not None and meta.get("seed") is not None and int(meta["seed"]) != int(seed):
            problems.append(f"seed {meta['seed']} != {seed}")
        if meta.get("model_revision") not in (None, revision):
            problems.append(f"model_revision {meta.get('model_revision')} != {revision}")
    if problems:
        raise AdapterError("Adapter check failed for " + str(adapter_dir) + ": " + "; ".join(problems))
    return {"adapter_dir": str(adapter_dir.resolve()),
            "adapter_model_sha256": sha256_file(weights),
            "adapter_config_sha256": sha256_file(cfg_path),
            "adapter_config": {k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout",
                                                       "target_modules", "base_model_name_or_path")},
            "condition": condition if condition is not None else (meta or {}).get("condition"),
            "seed": seed if seed is not None else (meta or {}).get("seed"),
            "training_metadata": ({k: meta.get(k) for k in ("condition", "method", "seed",
                                                            "tokens_consumed", "model_revision")
                                   if k in meta} if meta else None)}


def load_adapter_verified(model, adapter_dir):
    """Wrap ``model`` with the adapter and prove every saved LoRA tensor was loaded."""
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file

    try:
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise AdapterError(f"PEFT could not load {adapter_dir}: {exc}") from exc
    saved = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    live = {n.replace(".default", ""): p for n, p in peft_model.named_parameters() if "lora_" in n}
    if not saved:
        raise AdapterError("Adapter file contains no tensors.")
    missing = [k for k in saved if k not in live]
    unused = [k for k in live if k not in saved]
    if missing or unused:
        raise AdapterError(f"Adapter tensor mismatch: missing {missing[:3]}, not in file {unused[:3]}")
    max_err = 0.0
    for k, t in saved.items():
        p = live[k].detach().to("cpu", torch.float32)
        if p.shape != t.shape:
            raise AdapterError(f"Shape mismatch for {k}: {tuple(p.shape)} vs {tuple(t.shape)}")
        max_err = max(max_err, float((p - t.float()).abs().max()))
    if max_err != 0.0:
        raise AdapterError(f"Loaded LoRA weights differ from the file (max |diff| {max_err}).")
    if all(float(t.abs().max()) == 0.0 for k, t in saved.items() if "lora_B" in k):
        raise AdapterError("All lora_B tensors are zero: this adapter is untrained.")
    peft_model.eval()
    return peft_model, {"tensors_loaded": len(saved), "max_abs_diff_vs_file": max_err}


def pool_hidden_states(hidden_states, include_marker: bool):
    """hidden_states: tuple of [1, T, d] tensors -> np.float32 [layers, d]."""
    import torch

    start = 0 if include_marker else 1
    pooled = []
    for li, h in enumerate(hidden_states):
        h32 = h[0, start:, :].float()
        if not torch.isfinite(h32).all():
            raise FloatingPointError(f"Non-finite hidden state at layer {li}.")
        pooled.append(h32.mean(dim=0))
    out = torch.stack(pooled).cpu().numpy().astype(np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite pooled representation.")
    return out


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    tokenizer = load_tokenizer(args.revision, args.allow_download)
    rows, source_files = load_flores_aligned(args.split)

    kept, excluded = [], []
    for r in rows:
        ids, counts = {}, {}
        for lang in LANGS:
            text_ids = tokenizer.encode(r[lang], add_special_tokens=False)
            counts[lang] = len(text_ids)
            ids[lang], status = format_phase5(text_ids, tokenizer.eos_token_id,
                                              args.max_length, "exclude")
            if status != "ok":
                break
        else:
            kept.append({"row": r["row"], "id": r["id"], "url": r["url"],
                         "ids": ids, "text_tokens": counts})
            continue
        excluded.append({"row": r["row"], "text_tokens": counts, "reason": status})
    if args.limit:
        kept = kept[: args.limit]
    if len(kept) < 4:
        raise ValueError("Fewer than 4 aligned sentences remain.")
    tok_summary = {lang: {"sentences": len(kept),
                          "text_tokens_total": int(sum(k["text_tokens"][lang] for k in kept)),
                          "text_tokens_mean": float(np.mean([k["text_tokens"][lang] for k in kept])),
                          "text_tokens_max": int(max(k["text_tokens"][lang] for k in kept))}
                   for lang in LANGS}
    preflight = {"aligned_rows": len(rows), "kept": len(kept),
                 "excluded_over_length_any_language": len(excluded),
                 "excluded_rows": excluded, "tokens": tok_summary,
                 "pooling": "mean over text tokens" + (" incl. EOS marker" if args.include_marker
                                                       else " (EOS marker excluded)")}
    print("PREFLIGHT:")
    print_json(preflight)

    adapter = None
    if args.adapter_dir is not None:
        adapter = adapter_provenance(args.adapter_dir, args.condition, args.seed, args.revision)
        print("ADAPTER:")
        print_json(adapter)
    if args.dry_run:
        print("Dry run: no model loaded, nothing written.")
        return 0

    import torch

    name = args.name or f"flores_{args.split}_n{len(kept)}"
    final_dir = args.output_root / name
    staging = new_output_dir(final_dir)
    try:
        device, dtype = device_and_dtype(args.dtype)
        model = load_base_model(dtype, device, args.revision, args.allow_download)
        if adapter is not None:
            model, adapter["load_check"] = load_adapter_verified(model, args.adapter_dir)
        model.eval()
        n_states = model.config.num_hidden_layers + 1
        d = model.config.hidden_size
        reps = {lang: np.lib.format.open_memmap(staging / f"{lang}.npy", mode="w+",
                                                dtype=np.float32, shape=(len(kept), n_states, d))
                for lang in LANGS}
        with torch.inference_mode():
            for i, k in enumerate(kept):
                for lang in LANGS:
                    x = torch.tensor([k["ids"][lang]], dtype=torch.long, device=device)
                    out = model(input_ids=x, attention_mask=torch.ones_like(x),
                                output_hidden_states=True, use_cache=False, return_dict=True)
                    if len(out.hidden_states) != n_states:
                        raise RuntimeError("Unexpected number of hidden states.")
                    reps[lang][i] = pool_hidden_states(out.hidden_states, args.include_marker)
                    del out
                if (i + 1) % 50 == 0:
                    print(f"{i + 1}/{len(kept)} sentences")
        for lang in LANGS:
            reps[lang].flush()
            del reps[lang]
        with open(staging / "sentences.jsonl", "w", encoding="utf-8") as f:
            for i, k in enumerate(kept):
                f.write(json.dumps({"position": i, "flores_row": k["row"], "flores_id": k["id"],
                                    "document": k["url"], "text_tokens": k["text_tokens"]},
                                   ensure_ascii=False) + "\n")
        metadata = {
            "phase": "4_repaired", "created_utc": utc_now(), "elapsed_seconds": time.time() - t0,
            "argv": sys.argv, "model_id": MODEL_ID, "model_revision": args.revision,
            "device": str(device), "model_dtype": str(dtype), "pooling_dtype": "float32",
            "format": "Phase 5: [EOS] + text, no truncation (over-length excluded)",
            "pooling": preflight["pooling"], "max_length": args.max_length,
            "source": f"FLORES-200 {args.split}, 3-way aligned via English",
            "source_files": {str(p): sha256_file(p) for p in source_files},
            "n_examples": len(kept), "n_hidden_states": n_states, "hidden_size": d,
            "hidden_state_index_meaning": "0=embeddings, 1..L=decoder layers, "
                                          "last=after final RMSNorm",
            "array_shape": [len(kept), n_states, d],
            "excluded": excluded, "tokens": tok_summary,
            "adapter": adapter,
            "model_mode": "eval (LoRA dropout off)" if adapter else "eval",
            "environment": environment_info(), "git": git_info(),
            "artifacts": {},
        }
        for fname in [f"{l}.npy" for l in LANGS] + ["sentences.jsonl"]:
            metadata["artifacts"][fname] = {"sha256": sha256_file(staging / fname)}
        write_json(staging / "metadata.json", metadata)
        out_dir = finalize_output_dir(staging, final_dir)
    except BaseException:
        abandon_output_dir(staging)
        raise
    print(f"Saved: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
