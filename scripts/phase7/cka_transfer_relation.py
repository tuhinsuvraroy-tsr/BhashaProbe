#!/usr/bin/env python3
"""Exploratory relation between representation geometry and transfer (Experiment D).

Observations: the 6 directed language pairs A->B (A != B).
Outcome: T_{A->B}, the BPB gain on B of the schedule-matched A-only adapter
(Experiment A), mean over seeds (and per seed).
Predictors, per hidden-state band (early 1-9, middle 10-27, late 28-36,
final state 36, all 0-36), with all dimensions and with outlier dimensions
0/4/21 excluded:
  * base-model linear CKA(A, B)  (symmetric: only 3 distinct values);
  * adapter-induced change dCKA_A(A, B) = CKA_{A-only}(A, B) - CKA_base(A, B)
    (differs by direction).
Statistics: Pearson and Spearman correlation, exact permutation p-value over
all 720 orderings of the 6 outcomes.  With 6 points (3 distinct base-CKA
values) none of this is confirmatory; no significance is claimed from layers
or sentences.  Per-seed correlations are reported to show their spread.

Inputs: results/phase7/cka/<analysis>/cross_language_cka_change.csv and
results/phase7/statistics/final/transfer_per_seed.csv.
Output: results/phase7/statistics/cka_transfer_relation.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "hi", "bn")
BANDS = {"early_1_9": (1, 9), "middle_10_27": (10, 27), "late_28_36": (28, 36), "final_36": (36, 36), "all_0_36": (0, 36)}
DIRECTED = [(a, b) for a in LANGS for b in LANGS if a != b]


def pair_key(a, b):
    order = {"en": 0, "hi": 1, "bn": 2}
    x, y = sorted((a, b), key=order.get)
    return f"{x}_{y}"


def rankdata(x):
    from scipy.stats import rankdata as rd
    return rd(x)


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.std(x) == 0 or np.std(y) == 0:
        return None, None, None
    pr = float(np.corrcoef(x, y)[0, 1])
    sr = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    perms = [float(np.corrcoef(x, np.asarray(p))[0, 1]) for p in itertools.permutations(y)]
    p_exact = float(np.mean([abs(r) >= abs(pr) - 1e-12 for r in perms]))
    return pr, sr, p_exact


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-all", type=Path, required=True, help="CKA analysis dir, all dimensions")
    ap.add_argument("--analysis-excl", type=Path, required=True, help="CKA analysis dir, outlier dims excluded")
    ap.add_argument("--transfer", type=Path, default=ROOT / "results/phase7/statistics/final/transfer_per_seed.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase7/statistics/cka_transfer_relation.json")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    tr = [r for r in csv.DictReader(open(args.transfer)) if r["group"] == "A"]
    T = {}
    for r in tr:
        T.setdefault((r["condition"], r["eval_language"]), {})[int(r["seed"])] = float(r["T"])
    seeds = sorted({int(r["seed"]) for r in tr})
    y_mean = [float(np.mean(list(T[(a, b)].values()))) for a, b in DIRECTED]
    result = {"observations": [f"{a}->{b}" for a, b in DIRECTED], "outcome_T_mean": dict(zip([f"{a}->{b}" for a, b in DIRECTED], y_mean)),
              "n_observations": 6, "n_distinct_base_cka_values": 3, "seeds": seeds, "versions": {}}
    for version, d in (("all_dims", args.analysis_all), ("outlier_dims_excluded", args.analysis_excl)):
        rows = list(csv.DictReader(open(Path(d) / "cross_language_cka_change.csv")))
        base, change = {}, {}
        for r in rows:
            h = int(r["hidden_state"])
            base.setdefault(r["pair"], {})[h] = float(r["base_cka"])
            if r["condition"].startswith("A_"):
                lang = r["condition"][2:]
                change.setdefault((lang, r["pair"], int(r["seed"])), {})[h] = float(r["change"])
        out = {}
        for band, (lo, hi) in BANDS.items():
            def bmean(dct):
                return float(np.mean([v for k, v in dct.items() if lo <= k <= hi]))
            x_base = [bmean(base[pair_key(a, b)]) for a, b in DIRECTED]
            x_change = [float(np.mean([bmean(change[(a, pair_key(a, b), s)]) for s in seeds])) for a, b in DIRECTED]
            pr, sr, p = corr(x_base, y_mean)
            pr2, sr2, p2 = corr(x_change, y_mean)
            per_seed = []
            for s in seeds:
                ys = [T[(a, b)][s] for a, b in DIRECTED]
                xs = [bmean(change[(a, pair_key(a, b), s)]) for a, b in DIRECTED]
                per_seed.append(corr(xs, ys)[0])
            out[band] = {"x_base_cka": dict(zip(result["observations"], x_base)),
                         "x_delta_cka_from_source_adapter": dict(zip(result["observations"], x_change)),
                         "base_cka_vs_T": {"pearson": pr, "spearman": sr, "p_exact_permutation": p},
                         "delta_cka_vs_T": {"pearson": pr2, "spearman": sr2, "p_exact_permutation": p2,
                                            "pearson_per_seed": per_seed}}
        result["versions"][version] = out
    result["interpretation_limits"] = ("6 directed pairs from 3 languages; base CKA is symmetric so A->B and B->A "
                                       "share a predictor value; permutation p-values with n = 6 have a minimum of "
                                       "2/720 and no multiplicity correction across bands/versions is applied because "
                                       "the analysis is exploratory.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for v, bands in result["versions"].items():
        for band, r in bands.items():
            print(v, band, "base:", {k: (round(x, 3) if x is not None else None) for k, x in r["base_cka_vs_T"].items()},
                  "| dCKA:", {k: (round(x, 3) if isinstance(x, float) else None) for k, x in r["delta_cka_vs_T"].items() if k != "pearson_per_seed"})
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
