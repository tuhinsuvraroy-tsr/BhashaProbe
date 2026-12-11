#!/usr/bin/env python3
"""CKA sensitivity to sample size and layer selection (Experiment D robustness).

Draws document-level subsamples of the 997 FLORES-dev sentences (25/50/75% of
the 281 documents, without replacement, 200 draws each) and recomputes linear
CKA from the full-sample Gram matrices restricted to the drawn rows.
Reported per hidden-state band (early, middle, late, final state 36):
  * base-model cross-language CKA (all dimensions and outlier dims 0/4/21 excluded);
  * the adapter-induced change for the schedule-matched monolingual adapters
    (outlier dims excluded), seed-averaged.
For each quantity: full-sample value, and mean / SD / 2.5-97.5% range over draws.

Output: results/phase7/statistics/cka_sensitivity.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / "scripts/phase4_repaired"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import cka_lib as ck  # noqa: E402

LANGS = ("en", "hi", "bn")
PAIRS = (("en", "hi"), ("en", "bn"), ("hi", "bn"))
BANDS = {"early_1_9": (1, 9), "middle_10_27": (10, 27), "late_28_36": (28, 36), "final_36": (36, 36)}
BASE = ROOT / "results/phase4_repaired/representations/flores_dev_n997"
REPS = ROOT / "results/phase7/representations"
EXCL = (0, 4, 21)


def grams(rep_dir, keep):
    out = {}
    for l in LANGS:
        x = np.load(Path(rep_dir) / f"{l}.npy", mmap_mode="r")
        out[l] = [ck.gram(np.asarray(x[:, h, :], dtype=np.float32)[:, keep] if keep is not None
                          else np.asarray(x[:, h, :], dtype=np.float32)) for h in range(x.shape[1])]
    return out


def cka_sub(k, l, idx):
    kc = ck.center_gram(k[np.ix_(idx, idx)])
    lc = ck.center_gram(l[np.ix_(idx, idx)])
    return ck.cka_from_centered(kc, lc)


def band_values(G, idx):
    """{pair: {band: mean CKA over band states}} for one model on the rows idx."""
    out = {}
    for a, b in PAIRS:
        per_state = [cka_sub(G[a][h], G[b][h], idx) for h in range(len(G[a]))]
        out[f"{a}_{b}"] = {band: float(np.mean(per_state[lo:hi + 1])) for band, (lo, hi) in BANDS.items()}
    return out


def summarise(full, draws):
    res = {}
    for pair in full:
        res[pair] = {}
        for band in full[pair]:
            v = np.array([d[pair][band] for d in draws])
            res[pair][band] = {"full_sample": full[pair][band], "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                               "q025": float(np.quantile(v, 0.025)), "q975": float(np.quantile(v, 0.975))}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase7/statistics/cka_sensitivity.json")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    sents = [json.loads(l) for l in open(BASE / "sentences.jsonl")]
    docs = np.array([s["document"] for s in sents])
    udocs = np.unique(docs)
    keep = np.ones(2560, bool); keep[list(EXCL)] = False
    rng = np.random.default_rng(0)
    samples = {f: [np.flatnonzero(np.isin(docs, rng.choice(udocs, int(round(f * len(udocs))), replace=False)))
                   for _ in range(args.draws)] for f in args.fractions}
    full_idx = np.arange(len(sents))
    result = {"draws": args.draws, "fractions": args.fractions, "n_documents": int(len(udocs)), "bands": BANDS,
              "base": {}, "A_only_change_excluded_dims": {}}
    for version, kp in (("all_dims", None), ("outlier_dims_excluded", keep)):
        G = grams(BASE, kp)
        full = band_values(G, full_idx)
        result["base"][version] = {str(f): summarise(full, [band_values(G, idx) for idx in samples[f]])
                                   for f in args.fractions}
        print("base", version, "done", flush=True)
    Gb = grams(BASE, keep)
    for lang in LANGS:
        runs = sorted((REPS / f"A_{lang}").glob("seed_*"))
        if not runs:
            continue
        Gs = [grams(r, keep) for r in runs]

        def change(idx):
            b = band_values(Gb, idx)
            ads = [band_values(G, idx) for G in Gs]
            return {p: {band: float(np.mean([a[p][band] for a in ads]) - b[p][band]) for band in BANDS} for p in b}
        full = change(full_idx)
        result["A_only_change_excluded_dims"][lang] = {
            "runs": [str(r.relative_to(ROOT)) for r in runs],
            **{str(f): summarise(full, [change(idx) for idx in samples[f]]) for f in args.fractions}}
        print("A", lang, "done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
