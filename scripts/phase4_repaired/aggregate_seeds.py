#!/usr/bin/env python3
"""Combine repaired gradient runs that differ only in seed (cheap).

Checks that every run passes provenance verification, that seeds are
distinct, and that the configuration is identical apart from the seed.
Reports per-seed values, mean and SD (ddof=1) of aggregate cosines (global,
per module, per layer), sign consistency, and, when raw aggregate gradients
were saved, the cross-seed cosine of the *same* language (a direct check of
how much the measured direction depends on seed/initialisation).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from analyze_gradients import load_verified_run
from p4r_common import (LANGS, abandon_output_dir, finalize_output_dir, new_output_dir,
                        utc_now, write_json)
import gradients_lib as gl

IGNORED_META_KEYS = {"seed", "created_utc", "elapsed_seconds", "argv", "artifacts",
                     "state_hash_sha256", "warmup", "measurement", "environment", "git",
                     "init_adapter"}


def comparable_config(meta):
    cfg = {k: v for k, v in meta.items() if k not in IGNORED_META_KEYS}
    m = meta["measurement"]
    cfg["measurement"] = {k: m[k] for k in ("source", "truncation_policy", "blocks",
                                            "block_tokens_per_language")}
    w = meta.get("warmup") or {}
    cfg["warmup"] = {k: w.get(k) for k in ("updates", "tokens_per_update",
                                           "learning_rate", "weight_decay", "schedule")}
    return cfg


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    return {"per_seed": [float(x) for x in v], "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max()),
            "all_negative": bool((v < 0).all()), "all_positive": bool((v > 0).all())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if len(args.run_dirs) < 2:
        ap.error("Need at least two runs.")

    runs = [load_verified_run(d) for d in args.run_dirs]
    seeds = [m["seed"] for m, _, _ in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds: {seeds}")
    ref = comparable_config(runs[0][0])
    for (m, _, names), d in zip(runs[1:], args.run_dirs[1:]):
        if comparable_config(m) != ref:
            raise ValueError(f"Configuration of {d} differs from {args.run_dirs[0]} "
                             "beyond the seed.")
        if names != runs[0][2]:
            raise ValueError(f"Parameter set of {d} differs.")
    names = runs[0][2]
    summaries = [gl.summarize_grams(n, d["grams_blocks"], d["grams_total"])
                 for _, d, n in runs]
    pairs = summaries[0]["pairs"]

    result = {"created_utc": utc_now(), "seeds": seeds,
              "runs": [{"run_dir": str(Path(d).resolve()), "seed": m["seed"],
                        "gradients_npz_sha256": m["artifacts"]["gradients.npz"]["sha256"],
                        "state_hash_sha256": m["state_hash_sha256"]}
                       for d, (m, _, _) in zip(args.run_dirs, runs)],
              "global_aggregate_cosine": {}, "global_block_negative_fraction": {},
              "by_module_aggregate_cosine": {}, "by_layer_aggregate_cosine": {},
              "global_aggregate_norm": {}, "cross_seed_same_language_cosine": None}
    for p in pairs:
        result["global_aggregate_cosine"][p] = stats(
            [s["global"]["aggregate_cosine"][p] for s in summaries])
        result["global_block_negative_fraction"][p] = stats(
            [s["global"]["block_cosine"][p]["negative_fraction"] for s in summaries])
    for lang in LANGS:
        result["global_aggregate_norm"][lang] = stats(
            [s["global"]["aggregate_norm"][lang] for s in summaries])
    for mod in summaries[0]["by_module"]:
        result["by_module_aggregate_cosine"][mod] = {
            p: stats([s["by_module"][mod]["aggregate_cosine"][p] for s in summaries])
            for p in pairs}
    for layer in summaries[0]["by_layer"]:
        result["by_layer_aggregate_cosine"][layer] = {
            p: stats([s["by_layer"][layer]["aggregate_cosine"][p] for s in summaries])
            for p in pairs}

    if all(f"aggregate_{l}" in d.files for _, d, _ in runs for l in LANGS):
        cross = {}
        for lang in LANGS:
            vals = {}
            for (ma, da, _), (mb, db, _) in itertools.combinations(runs, 2):
                a = da[f"aggregate_{lang}"].astype(np.float64)
                b = db[f"aggregate_{lang}"].astype(np.float64)
                vals[f"{ma['seed']}_vs_{mb['seed']}"] = float(
                    a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            cross[lang] = vals
        result["cross_seed_same_language_cosine"] = cross
        result["cross_seed_note"] = (
            "Different seeds change LoRA initialisation, warm-up data order and "
            "measurement sentences. Low values mean the LoRA-space direction is "
            "seed-specific; compare with the full-weight reference.")

    staging = new_output_dir(args.output_dir)
    try:
        write_json(staging / "aggregate_summary.json", result)
        with open(staging / "layer_cosines_across_seeds.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["layer", "pair", "mean", "sd", "min", "max"] +
                       [f"seed_{s}" for s in seeds])
            for layer, d in sorted(result["by_layer_aggregate_cosine"].items(),
                                   key=lambda x: int(x[0])):
                for p in pairs:
                    s = d[p]
                    w.writerow([layer, p, s["mean"], s["sd"], s["min"], s["max"]] +
                               s["per_seed"])
        finalize_output_dir(staging, args.output_dir)
    except BaseException:
        abandon_output_dir(staging)
        raise
    print(json.dumps({"seeds": seeds,
                      "global_aggregate_cosine": {p: {k: v for k, v in s.items()
                                                      if k in ("mean", "sd", "per_seed")}
                                                  for p, s in result["global_aggregate_cosine"].items()},
                      "cross_seed_same_language_cosine": result["cross_seed_same_language_cosine"]},
                     indent=2))
    print(f"Saved: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
