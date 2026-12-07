#!/usr/bin/env python3
"""Build the persisted Phase 5 transfer matrix (corpus BPB) with explicit provenance.

Primary metric: corpus BPB = sum NLL / (ln 2 * sum UTF-8 bytes) over the 1,012
FLORES devtest sentences.  Improvement: delta = BPB(base) - BPB(adapter);
positive = better.  BPB is compared only within an evaluation language.

Every cell records the evaluation file it came from and a status:

  valid            evaluation of the run's 200k-token adapter; the adapter path
                   was not recorded by the original evaluator but the summary
                   is consistent with the other seeds (see notes)
  corrected        re-evaluated on 2026-12-07 with the provenance-recording
                   evaluator (adapter path + SHA-256 in the summary)
  superseded       an earlier evaluation shown to have scored the wrong adapter
                   (kept for the record; excluded from means)
  historical_pilot the 20k-token pilot (50-sentence evaluation); never mixed in

Outputs (refuses to overwrite): <out>/transfer_matrix.csv, transfer_matrix.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase7"))
import p7_stats as st  # noqa: E402

EVAL = ROOT / "results/phase5/evaluation"
CONDITIONS = ("en", "hi", "bn", "multi")
SEEDS = (42, 123, 2026)
LANGS = ("en", "hi", "bn")


def sources(cond, seed, kind):
    """Ordered candidate sources: (status, directory, label, note)."""
    tag = "final" if kind == "final" else "midrun"
    old_dir = EVAL / ("adapters_full" if kind == "final" else "midrun_full")
    corrected = EVAL / "corrected_provenance"
    out = []
    if (corrected / f"{cond}_seed{seed}_{tag}_summary.json").exists():
        out.append(("corrected", corrected, f"{cond}_seed{seed}_{tag}",
                    "re-evaluated with adapter path and SHA-256 recorded"))
        if cond == "en" and seed == 42:
            rerun = EVAL / ("adapters_full_corrected" if kind == "final" else "midrun_full_corrected")
            if (rerun / f"{cond}_seed{seed}_{tag}_summary.json").exists():
                out.append(("duplicate_rerun_without_provenance", rerun, f"{cond}_seed{seed}_{tag}",
                            "user re-run of 2026-12-06 with the original evaluator (adapter not recorded)"))
            out.append(("superseded", old_dir, f"{cond}_seed{seed}_{tag}",
                        "scored the 20k-token pilot adapter "
                        + ("(final_20005_tokens)" if kind == "final" else "(likely checkpoint_6684_tokens)")))
        else:
            out.append(("superseded_by_provenance_rerun", old_dir, f"{cond}_seed{seed}_{tag}",
                        "original evaluation without recorded adapter path"))
    else:
        out.append(("valid", old_dir, f"{cond}_seed{seed}_{tag}",
                    "adapter path not recorded by the original evaluator"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/phase5")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    outs = [args.out / "transfer_matrix.csv", args.out / "transfer_matrix.json"]
    if any(p.exists() for p in outs):
        raise FileExistsError(f"Refusing to overwrite {[str(p) for p in outs if p.exists()]}")
    texts = {l: [r["text"] for r in st.read_jsonl(ROOT / f"data/processed/phase5/eval/flores_devtest/{l}.jsonl")]
             for l in LANGS}
    docs = st.flores_devtest_documents(ROOT)
    base = {l: st.validate_eval_rows(st.read_jsonl(EVAL / f"base/base_{l}_per_example.jsonl"), texts[l], f"base {l}")
            for l in LANGS}
    base_bpb = {l: st.corpus_bpb(base[l]) for l in LANGS}
    rows, cross_checks = [], []
    for kind in ("final", "midrun"):
        for cond in CONDITIONS:
            if cond == "multi" and kind == "midrun":
                continue
            for seed in SEEDS:
                cand = sources(cond, seed, kind)
                loaded = {}
                for status, d, label, note in cand:
                    summ = json.loads((d / f"{label}_summary.json").read_text(encoding="utf-8"))
                    adapter = summ.get("adapter") or {}
                    for l in LANGS:
                        r = st.validate_eval_rows(st.read_jsonl(d / f"{label}_{l}_per_example.jsonl"),
                                                  texts[l], f"{status} {label} {l}")
                        loaded[(status, l)] = r
                        bpb = st.corpus_bpb(r)
                        delta = base_bpb[l] - bpb
                        ci = st.document_bootstrap_delta(base[l], r, docs, args.n_boot, seed=0)
                        rows.append({"checkpoint": kind, "condition": cond, "seed": seed, "eval_language": l,
                                     "status": status, "corpus_bpb": bpb, "base_corpus_bpb": base_bpb[l],
                                     "delta_bpb_vs_base": delta, "delta_ci95_low_doc_bootstrap": ci[0],
                                     "delta_ci95_high_doc_bootstrap": ci[1],
                                     "mean_sentence_delta": st.mean_sentence_bpb(base[l]) - st.mean_sentence_bpb(r),
                                     "n": len(r), "source": str((d / f"{label}_{l}_per_example.jsonl").relative_to(ROOT)),
                                     "adapter_dir": adapter.get("adapter_dir_relative"),
                                     "adapter_sha256": adapter.get("adapter_model_sha256"),
                                     "adapter_tokens_consumed": (adapter.get("training_metadata") or {}).get("tokens_consumed"),
                                     "note": note})
                for other in cand[1:]:
                    for l in LANGS:
                        a, b = loaded[(cand[0][0], l)], loaded[(other[0], l)]
                        diff = max(abs(x["nll_nats"] - y["nll_nats"]) for x, y in zip(a, b))
                        cross_checks.append({"checkpoint": kind, "condition": cond, "seed": seed, "eval_language": l,
                                             "new": cand[0][0], "compared_with": other[0],
                                             "max_abs_nll_difference": diff, "identical": diff == 0.0})
    usable = ("valid", "corrected")
    summary = {}
    for kind in ("final", "midrun"):
        for cond in CONDITIONS:
            for l in LANGS:
                vals = {r["seed"]: r["delta_bpb_vs_base"] for r in rows
                        if r["checkpoint"] == kind and r["condition"] == cond and r["eval_language"] == l
                        and r["status"] in usable}
                if vals:
                    bpbs = [r["corpus_bpb"] for r in rows if r["checkpoint"] == kind and r["condition"] == cond
                            and r["eval_language"] == l and r["status"] in usable]
                    s = st.seed_stats(list(vals.values()))
                    summary[f"{kind}|{cond}|{l}"] = {"checkpoint": kind, "condition": cond, "eval_language": l,
                                                     "corpus_bpb_mean": sum(bpbs) / len(bpbs),
                                                     "delta": s, "seeds": sorted(vals)}
    args.out.mkdir(parents=True, exist_ok=True)
    with open(outs[0], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    outs[1].write_text(json.dumps({
        "metric": "corpus BPB on FLORES-200 devtest (1,012 sentences per language)",
        "delta_definition": "BPB(base) - BPB(adapter); positive = improvement",
        "uncertainty": "seed-level t intervals (primary); FLORES-document bootstrap per run (secondary)",
        "base_corpus_bpb": base_bpb, "cells": summary, "rows": rows,
        "provenance_cross_checks": cross_checks,
        "historical_pilot": {"source": "results/phase5/pilot/", "note": "20k-token pilot evaluated on 50 sentences; "
                             "not part of the matrix"}}, indent=2), encoding="utf-8")
    print("Saved:", *outs, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
