#!/usr/bin/env python3
"""Total and control-adjusted cross-lingual transfer from evaluation outputs.

    T_{A->B}          = BPB_B(base) - BPB_B(A)
    T^specific_{A->B} = T_{A->B} - T_{control->B}     (operational, not causal)

Input: a registry YAML mapping each training condition to per-seed evaluation
outputs (directory + run label written by scripts/phase5/evaluate_transfer.py):

    base: {dir: results/phase5/evaluation/base, label: base}
    conditions:
      hi: {42: {dir: ..., label: hi_seed42_final}, 123: {...}}
      shuffled_hi: {...}
    controls: {shuffled_hi: [hi]}     # control -> conditions it adjusts

Every evaluation file is validated (1,012 rows, FLORES order, finite NLL,
byte counts).  Seed-level statistics are primary; Holm correction is applied
across all (condition, evaluation-language) cells of a table.
Outputs (never overwritten): <out>/transfer_total.csv, transfer_specific.csv,
summary.json, transfer_total_heatmap.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from p7_common import ROOT, load_yaml, relative
import p7_stats as st

LANGS = ("en", "hi", "bn")


def load_registry(path):
    reg = load_yaml(path)
    reg["conditions"] = {c: {int(s): v for s, v in seeds.items()} for c, seeds in reg["conditions"].items()}
    return reg


def eval_rows(entry, lang, texts):
    d = ROOT / entry["dir"]
    return st.validate_eval_rows(st.read_jsonl(d / f"{entry['label']}_{lang}_per_example.jsonl"),
                                 texts[lang], f"{entry['dir']}/{entry['label']} {lang}")


def total_transfer(reg, texts):
    base = {l: eval_rows(reg["base"], l, texts) for l in LANGS}
    out = {}
    for cond, seeds in reg["conditions"].items():
        for seed, entry in seeds.items():
            for l in LANGS:
                out[(cond, seed, l)] = st.paired_corpus_delta(base[l], eval_rows(entry, l, texts))
    return out


def table(values, conds):
    rows = []
    for cond in conds:
        for l in LANGS:
            per = {s: v for (c, s, ll), v in values.items() if c == cond and ll == l}
            if per:
                rows.append({"condition": cond, "eval_language": l, **{k: v for k, v in st.seed_stats(list(per.values())).items()
                                                                       if k != "per_seed"},
                             "per_seed": json.dumps({str(k): v for k, v in sorted(per.items())})})
    adj = st.holm([r["p_two_sided"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    return rows


def heatmap(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = sorted({r["condition"] for r in rows})
    m = np.full((len(conds), 3), np.nan)
    for r in rows:
        m[conds.index(r["condition"]), LANGS.index(r["eval_language"])] = r["mean"]
    fig, ax = plt.subplots(figsize=(5, 0.6 * len(conds) + 1.5))
    im = ax.imshow(m, cmap="viridis")
    ax.set_xticks(range(3), [l.upper() for l in LANGS])
    ax.set_yticks(range(len(conds)), conds)
    for i in range(len(conds)):
        for j in range(3):
            if np.isfinite(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xlabel("evaluation language")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label="mean ΔBPB vs base")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    reg = load_registry(args.registry)
    texts = {l: [r["text"] for r in st.read_jsonl(ROOT / f"data/processed/phase5/eval/flores_devtest/{l}.jsonl")]
             for l in LANGS}
    T = total_transfer(reg, texts)
    total_rows = table(T, list(reg["conditions"]))
    specific_rows = []
    for control, adjusted in (reg.get("controls") or {}).items():
        for cond in adjusted:
            for l in LANGS:
                tot = {s: v for (c, s, ll), v in T.items() if c == cond and ll == l}
                ctl = {s: v for (c, s, ll), v in T.items() if c == control and ll == l}
                if tot and ctl:
                    d = st.decompose(tot, ctl)
                    specific_rows.append({"condition": cond, "control": control, "eval_language": l,
                                          **{k: (json.dumps({str(a): b for a, b in v.items()}) if isinstance(v, dict) else
                                                 json.dumps(v) if isinstance(v, list) else v)
                                             for k, v in d.items()}})
    if specific_rows and all("p_two_sided" in r for r in specific_rows):
        for r, a in zip(specific_rows, st.holm([r.get("p_two_sided") for r in specific_rows])):
            r["p_holm"] = a
    args.out.mkdir(parents=True)
    for name, rows in (("transfer_total.csv", total_rows), ("transfer_specific.csv", specific_rows)):
        if rows:
            keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
            with open(args.out / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    heatmap(total_rows, args.out / "transfer_total_heatmap.png", "Total transfer T(A→B), corpus ΔBPB")
    (args.out / "summary.json").write_text(json.dumps({
        "registry": relative(args.registry), "definitions": st.__doc__,
        "total": total_rows, "specific": specific_rows}, indent=2, default=str), encoding="utf-8")
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
