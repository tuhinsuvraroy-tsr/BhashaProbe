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

from p4r_common import (DEFAULT_OUTPUT_ROOT, LANGS, MODEL_ID, MODEL_REVISION,
                        PHASE5_MAX_LENGTH, abandon_output_dir, device_and_dtype,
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
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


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
