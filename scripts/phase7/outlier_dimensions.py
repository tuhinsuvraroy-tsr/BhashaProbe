#!/usr/bin/env python3
"""Identify outlier hidden dimensions in the BASE-model representations.

Linear CKA is a ratio of HSIC terms built from Gram matrices, so a single
hidden dimension whose variance dwarfs the others can dominate it.  This
script applies a fixed rule to the base model only (never to adapters, so the
choice cannot be tuned to adapter results):

    flag dimension j if, for any language and hidden state, its share of the
    total variance (var_j / sum_k var_k, over the pooled sentence vectors)
    exceeds --threshold (default 0.05, i.e. 128 times the uniform share 1/2560).

For every flagged dimension it records where it is large and how concentrated
its variance is in a few sentences (sentence positions and FLORES ids only; no
text).  The flagged list is printed in the form expected by
compute_phase7_cka.py --exclude-dims.

Output: results/phase7/cka/outlier_dimensions/<rep dir name>.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from p7_common import BASE_REPRESENTATIONS, LANGS, PHASE7_RESULTS, relative, sha256_file


def variance_shares(x):
    """Per-dimension share of total variance for an (n, d) matrix (float64)."""
    v = np.asarray(x, dtype=np.float64).var(axis=0)
    total = v.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("degenerate representation matrix (zero or non-finite total variance)")
    return v / total


def flag_dimensions(reps, threshold, top_k=5):
    """reps: {lang: array (n, layers, d)}.  Returns {dim: [occurrence, ...]}."""
    flagged = {}
    for lang, arr in reps.items():
        for layer in range(arr.shape[1]):
            x = np.asarray(arr[:, layer, :], dtype=np.float64)
            share = variance_shares(x)
            for j in np.flatnonzero(share > threshold):
                c = x[:, j] - x[:, j].mean()
                sq = c ** 2
                order = np.argsort(-sq)
                flagged.setdefault(int(j), []).append({
                    "language": lang, "hidden_state": layer, "variance_share": float(share[j]),
                    f"top{top_k}_sentence_share_of_dim_variance": float(sq[order[:top_k]].sum() / sq.sum()),
                    f"top{top_k}_positions": [int(i) for i in order[:top_k]]})
    return flagged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep-dir", type=Path, default=BASE_REPRESENTATIONS)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    out = args.out or PHASE7_RESULTS / "cka" / "outlier_dimensions" / f"{args.rep_dir.name}.json"
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((args.rep_dir / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("adapter"):
        raise SystemExit("outlier_dimensions.py must be applied to BASE representations only.")
    reps = {l: np.load(args.rep_dir / f"{l}.npy", mmap_mode="r") for l in LANGS}
    sentences = [json.loads(x) for x in open(args.rep_dir / "sentences.jsonl", encoding="utf-8")]
    flagged = flag_dimensions(reps, args.threshold)
    for occ in flagged.values():
        for o in occ:
            o["top5_flores_ids"] = [sentences[i]["flores_id"] for i in o["top5_positions"]]
    dims = sorted(flagged)
    result = {
        "rep_dir": relative(args.rep_dir),
        "representation_sha256": {l: meta["artifacts"].get(f"{l}.npy", {}).get("sha256") for l in LANGS},
        "rule": f"variance share > {args.threshold} for any language and hidden state (base model only)",
        "threshold": args.threshold, "uniform_share": 1.0 / reps["en"].shape[2],
        "flagged_dims": dims, "exclude_dims_argument": ",".join(map(str, dims)),
        "occurrences": {str(j): flagged[j] for j in dims},
        "summary": {str(j): {"languages": sorted({o["language"] for o in flagged[j]}),
                             "hidden_states": sorted({o["hidden_state"] for o in flagged[j]}),
                             "max_variance_share": max(o["variance_share"] for o in flagged[j])} for j in dims}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for j in dims:
        print(f"dim {j}: {result['summary'][str(j)]}")
    print(f"--exclude-dims {result['exclude_dims_argument']}")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
