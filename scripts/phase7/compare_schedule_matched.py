#!/usr/bin/env python3
"""Comparison B: schedule-matched monolingual runs vs Phase 5 references.

Status: Phase 7 pilot (2026-12-07). Superseded by final_statistics.py (E2);
kept because it produced results/phase7/evaluation/B/comparison_1runs.json.

For every evaluated comparison-B run (results/phase7/evaluation/B/<lang>/
<lang>_seed<seed>_final_summary.json) this computes, on FLORES-200 devtest
(corpus BPB, positive = improvement):

  gain_vs_base           BPB(base) - BPB(B run)
  minus_phase5_midrun    BPB(Phase 5 mid-run, same condition and seed) - BPB(B run)
                         (same ~66.7k tokens; the mid-run schedule was for 200k tokens)
  multi_minus_b          BPB(B run) - BPB(Phase 5 multilingual final, same seed)
                         (multi saw ~66.7k tokens per language)

Each difference is paired on identical sentences and gets a FLORES-document
bootstrap interval, which reflects EVALUATION-sample uncertainty only.  Across
seeds (once several exist) the seed-level t statistics from p7_stats are the
primary inference; with a single seed no training-level inference is possible.

Output: results/phase7/evaluation/B/comparison_<n>runs.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from p7_common import LANGS, PHASE7_RESULTS, ROOT, relative
import p7_stats as st

PHASE5_EVAL = ROOT / "results/phase5/evaluation"


def phase5_rows(kind, condition, seed, lang):
    """Per-example rows of the Phase 5 reference, preferring provenance re-evaluations."""
    tag = "final" if kind == "final" else "midrun"
    label = f"{condition}_seed{seed}_{tag}_{lang}_per_example.jsonl"
    for d in (PHASE5_EVAL / "corrected_provenance", PHASE5_EVAL / ("adapters_full" if kind == "final" else "midrun_full")):
        if (d / label).is_file():
            return d / label
    raise FileNotFoundError(label)


def compare_rows(base, b_rows, mid, multi, docs, n_boot=2000):
    out = {"gain_vs_base": st.paired_corpus_delta(base, b_rows),
           "gain_vs_base_ci95": st.document_bootstrap_delta(base, b_rows, docs, n_boot, seed=0)}
    if mid is not None:
        out["minus_phase5_midrun"] = st.paired_corpus_delta(mid, b_rows)
        out["minus_phase5_midrun_ci95"] = st.document_bootstrap_delta(mid, b_rows, docs, n_boot, seed=0)
    if multi is not None:
        out["multi_minus_b"] = st.paired_corpus_delta(b_rows, multi)
        out["multi_minus_b_ci95"] = st.document_bootstrap_delta(b_rows, multi, docs, n_boot, seed=0)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", type=Path, default=PHASE7_RESULTS / "evaluation" / "B")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    summaries = sorted(args.eval_root.glob("*/*_seed*_final_summary.json"))
    if not summaries:
        raise SystemExit(f"No comparison-B evaluations under {args.eval_root}")
    out_path = args.out or args.eval_root / f"comparison_{len(summaries)}runs.json"
    if out_path.exists():
        raise FileExistsError(out_path)
    texts = {l: [r["text"] for r in st.read_jsonl(ROOT / f"data/processed/phase5/eval/flores_devtest/{l}.jsonl")]
             for l in LANGS}
    docs = st.flores_devtest_documents(ROOT)
    base = {l: st.validate_eval_rows(st.read_jsonl(PHASE5_EVAL / f"base/base_{l}_per_example.jsonl"), texts[l], f"base {l}")
            for l in LANGS}
    runs = []
    for sp in summaries:
        s = json.loads(sp.read_text(encoding="utf-8"))
        cond, seed = s["condition"], int(s["seed"])
        adapter = s.get("adapter") or {}
        tokens = (adapter.get("training_metadata") or {}).get("tokens_consumed")
        res = {"condition": cond, "seed": seed, "summary": relative(sp),
               "adapter_dir": adapter.get("adapter_dir_relative"), "adapter_sha256": adapter.get("adapter_model_sha256"),
               "tokens_consumed": tokens, "languages": {}}
        for l in LANGS:
            b_rows = st.validate_eval_rows(st.read_jsonl(sp.parent / f"{cond}_seed{seed}_final_{l}_per_example.jsonl"),
                                           texts[l], f"B {cond} s{seed} {l}")
            mid_p, multi_p = phase5_rows("midrun", cond, seed, l), phase5_rows("final", "multi", seed, l)
            mid = st.validate_eval_rows(st.read_jsonl(mid_p), texts[l], f"midrun {l}")
            multi = st.validate_eval_rows(st.read_jsonl(multi_p), texts[l], f"multi {l}")
            r = compare_rows(base[l], b_rows, mid, multi, docs, args.n_boot)
            r["references"] = {"phase5_midrun": relative(mid_p), "phase5_multi_final": relative(multi_p)}
            res["languages"][l] = r
        runs.append(res)
    across = {}
    for cond in sorted({r["condition"] for r in runs}):
        rs = [r for r in runs if r["condition"] == cond]
        across[cond] = {l: {k: st.seed_stats([r["languages"][l][k] for r in rs]) if len(rs) > 1 else
                            {"n_seeds": 1, "value": rs[0]["languages"][l][k], "note": "single seed: no training-level inference"}
                            for k in ("gain_vs_base", "minus_phase5_midrun", "multi_minus_b")} for l in LANGS}
    result = {"definition": __doc__.split("\n\n")[1], "n_runs": len(runs), "runs": runs, "across_seeds": across,
              "uncertainty": "document-bootstrap CIs = evaluation sample only; seed is the unit of inference"}
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for r in runs:
        print(r["condition"], r["seed"], {l: {k: round(v, 4) for k, v in r["languages"][l].items() if isinstance(v, float)}
                                          for l in LANGS})
    print("Saved:", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
