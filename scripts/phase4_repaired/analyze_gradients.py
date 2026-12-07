#!/usr/bin/env python3
"""Summarise one repaired gradient run (cheap; no model needed).

Refuses to run unless gradients.npz matches the SHA-256, seed and state hash
recorded in metadata.json, so every summary provably comes from the same seed
and model state as its gradients.  Writes <run-dir>/analysis/ (never
overwrites).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from p4r_common import (LANGS, finalize_output_dir, abandon_output_dir, new_output_dir,
                        sha256_file, utc_now, write_json)
import gradients_lib as gl


class ProvenanceError(RuntimeError):
    pass


def load_verified_run(run_dir):
    run_dir = Path(run_dir).resolve()
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    npz_path = run_dir / "gradients.npz"
    recorded = meta.get("artifacts", {}).get("gradients.npz", {}).get("sha256")
    actual = sha256_file(npz_path)
    if recorded != actual:
        raise ProvenanceError(f"gradients.npz hash {actual} != metadata {recorded}")
    data = np.load(npz_path, allow_pickle=False)
    if int(data["seed"]) != int(meta["seed"]):
        raise ProvenanceError(f"Seed mismatch: npz {int(data['seed'])} vs metadata {meta['seed']}")
    if str(data["state_hash"]) != meta["state_hash_sha256"]:
        raise ProvenanceError("Model-state hash mismatch between npz and metadata.")
    names = [str(x) for x in data["param_names"]]
    if names != meta["parameters"]["names"]:
        raise ProvenanceError("Parameter names differ between npz and metadata.")
    if tuple(str(x) for x in data["languages"]) != LANGS:
        raise ProvenanceError("Unexpected language order.")
    tokens = data["block_tokens"]
    if not (tokens == tokens[:, :1]).all():
        raise ProvenanceError("Languages do not have equal predicted tokens per block.")
    return meta, data, names


def analyze(run_dir):
    meta, data, names = load_verified_run(run_dir)
    summary = gl.summarize_grams(names, data["grams_blocks"], data["grams_total"])
    per_tensor_norms = {
        lang: float(np.sqrt(np.clip(data["grams_total"][:, i, i], 0, None)).min())
        for i, lang in enumerate(LANGS)}
    lora_parts = {}
    for part, idx in gl.group_indices(names, lambda i: i["lora"]).items():
        lora_parts[part] = {lang: float(np.sqrt(data["grams_total"][idx, i, i].sum()))
                            for i, lang in enumerate(LANGS)}
    return {
        "created_utc": utc_now(),
        "source": {"run_dir": str(Path(run_dir).resolve()), "seed": meta["seed"],
                   "mode": meta["mode"], "run_name": meta["run_name"],
                   "gradients_npz_sha256": meta["artifacts"]["gradients.npz"]["sha256"],
                   "state_hash_sha256": meta["state_hash_sha256"],
                   "model_revision": meta["model_revision"]},
        "n_blocks": int(data["grams_blocks"].shape[0]),
        "predicted_tokens_per_language_per_block": int(data["block_tokens"][0, 0]),
        "n_tensors": len(names),
        "min_per_tensor_aggregate_norm": per_tensor_norms,
        "lora_part_aggregate_norms": lora_parts or None,
        "summary": summary,
        "notes": [
            "Cosines are exact, computed from float64 inner products of float32 gradients.",
            "block_cosine CIs resample blocks (disjoint, equal-token samples); with few "
            "blocks they are coarse and are descriptive, not hypothesis tests.",
            "Negative cosine indicates conflict for that unit; aggregate cosine alone does "
            "not establish or exclude conflict at the update level.",
        ],
    }


def write_csvs(out_dir, result):
    pairs = result["summary"]["pairs"]
    with open(out_dir / "layer_cosines.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "pair", "aggregate_cosine", "block_mean", "block_sd",
                    "block_negative_fraction"] + [f"norm_{l}" for l in LANGS])
        for layer, s in sorted(result["summary"]["by_layer"].items(), key=lambda x: int(x[0])):
            for p in pairs:
                b = s["block_cosine"][p]
                w.writerow([layer, p, s["aggregate_cosine"][p], b["mean"], b["sd"],
                            b["negative_fraction"]] + [s["aggregate_norm"][l] for l in LANGS])
    with open(out_dir / "global_block_cosines.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["block"] + pairs)
        g = result["summary"]["global"]["block_cosine"]
        for b in range(result["n_blocks"]):
            w.writerow([b] + [g[p]["values"][b] for p in pairs])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    result = analyze(args.run_dir)
    final = args.run_dir.resolve() / "analysis"
    staging = new_output_dir(final)
    try:
        write_json(staging / "summary.json", result)
        write_csvs(staging, result)
        finalize_output_dir(staging, final)
    except BaseException:
        abandon_output_dir(staging)
        raise
    g = result["summary"]["global"]
    print(json.dumps({"seed": result["source"]["seed"],
                      "aggregate_cosine": g["aggregate_cosine"],
                      "aggregate_norm": g["aggregate_norm"],
                      "layer_block_conflict": result["summary"]["layer_block_conflict"]},
                     indent=2))
    print(f"Saved: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
