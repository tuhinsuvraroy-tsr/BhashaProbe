#!/usr/bin/env python3
"""Final statistical analysis of Experiments A-C (predeclared in
reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md).

Reads only saved per-sentence evaluation files.  Corpus BPB is recomputed
independently from the per-sentence NLL and byte counts and checked against
every evaluation summary.  Unit of inference: the training seed.  The
FLORES-article bootstrap (281 articles) is reported as test-set uncertainty
only.

Outputs (new directory, refuses to overwrite):
  results/phase7/statistics/final/
    final_statistics.json             every estimate, test, correction and robustness check
    transfer_per_seed.csv             T for every model x evaluation language (+ variants)
    transfer_matrix_mean.csv / _sd.csv
    paired_tests.csv                  E2-E5 with Holm-adjusted p-values
    figures/*.png                     heatmaps and seed-level comparison plots
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import p7_stats as st  # noqa: E402

LANGS = ("en", "hi", "bn")
SEEDS = (42, 123, 2026, 7, 3407)
E7 = ROOT / "results/phase7/evaluation"
LN2 = math.log(2)


def models():
    """(group, condition, seed, label, directory) of every model in the final programme."""
    out = []
    for s in SEEDS:
        for l in LANGS:
            out.append(("A", l, s, f"p7A_{l}_s{s}", E7 / "schedule_matched"))
        out.append(("B", "multi", s, f"p5_multi_s{s}" if s in (42, 123, 2026) else f"p7B_multi_s{s}",
                    E7 / "multilingual_reference"))
        out.append(("C", "shuffled_multi", s, f"p7C_shufmulti_s{s}", E7 / "shuffled_control"))
    return out


def corpus(rows, exclude_first=False):
    nll = sum(r["nll_nats"] for r in rows)
    b = sum(r["utf8_bytes"] for r in rows)
    if exclude_first:
        nll -= sum(r["first_token_nll_nats"] for r in rows)
        b -= sum(r["first_token_utf8_bytes"] for r in rows)
    return nll / (LN2 * b)


def holm_family(rows, key="p_two_sided"):
    # Rows without a p-value occur only under --allow-missing (a condition with
    # fewer than two seeds); they are left out of the family and marked.
    usable = [r for r in rows if r.get(key) is not None]
    adj = st.holm([r[key] for r in usable])
    for r, a in zip(usable, adj):
        r["p_holm"] = a
    for r in rows:
        r.setdefault("p_holm", None)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase7/statistics/final")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-missing", action="store_true", help="Analyse whatever exists (for testing only).")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    texts = {l: [r["text"] for r in st.read_jsonl(ROOT / f"data/processed/phase5/eval/flores_devtest/{l}.jsonl")]
             for l in LANGS}
    docs = st.flores_devtest_documents(ROOT)
    checks = {}

    # ---- base model (extended re-evaluation) and its agreement with the Phase 5 base evaluation
    base = {l: st.validate_eval_rows(st.read_jsonl(E7 / f"base_extended/base_{l}_per_example.jsonl"), texts[l], f"base {l}")
            for l in LANGS}
    p5base = {l: st.read_jsonl(ROOT / f"results/phase5/evaluation/base/base_{l}_per_example.jsonl") for l in LANGS}
    checks["base_reeval_equals_phase5_base"] = {
        l: max(abs(a["nll_nats"] - b["nll_nats"]) for a, b in zip(base[l], p5base[l])) for l in LANGS}
    base_bpb = {l: corpus(base[l]) for l in LANGS}
    base_bpb_x1 = {l: corpus(base[l], True) for l in LANGS}
    base_sent = {l: st.mean_sentence_bpb(base[l]) for l in LANGS}

    # ---- every model
    rows, data, missing, summary_mismatch = [], {}, [], []
    for group, cond, seed, label, d in models():
        f = {l: d / f"{label}_{l}_per_example.jsonl" for l in LANGS}
        if not all(p.is_file() for p in f.values()):
            missing.append(label)
            continue
        summ = json.loads((d / f"{label}_summary.json").read_text())
        for l in LANGS:
            r = st.validate_eval_rows(st.read_jsonl(f[l]), texts[l], f"{label} {l}")
            data[(group, cond, seed, l)] = r
            bpb = corpus(r)
            if abs(bpb - summ["languages"][l]["bits_per_byte"]) > 1e-12:
                summary_mismatch.append((label, l, bpb, summ["languages"][l]["bits_per_byte"]))
            rows.append({"group": group, "condition": cond, "seed": seed, "eval_language": l, "label": label,
                         "corpus_bpb": bpb, "T": base_bpb[l] - bpb,
                         "T_excluding_first_token": base_bpb_x1[l] - corpus(r, True),
                         "T_mean_sentence": base_sent[l] - st.mean_sentence_bpb(r),
                         "adapter_sha256": (summ.get("adapter") or {}).get("adapter_model_sha256")})
    if missing and not args.allow_missing:
        raise SystemExit(f"Missing evaluations: {missing}")
    reev = {}
    for s_ in (42, 123, 2026):
        if ("B", "multi", s_, "en") in data:
            orig_dir = ROOT / "results/phase5/evaluation/adapters_full"
            reev[str(s_)] = {l: max(abs(x["nll_nats"] - y["nll_nats"]) for x, y in zip(
                data[("B", "multi", s_, l)], st.read_jsonl(orig_dir / f"multi_seed{s_}_final_{l}_per_example.jsonl")))
                for l in LANGS}
    checks["phase5_multi_reeval_equals_original_max_abs_nll_diff"] = reev
    checks["corpus_bpb_recomputed_vs_summaries"] = {"mismatches": summary_mismatch, "n_checked": len(rows)}
    T = {(r["group"], r["condition"], r["seed"], r["eval_language"]): r for r in rows}

    def tvals(group, cond, lang, key="T", seeds=SEEDS):
        return {s: T[(group, cond, s, lang)][key] for s in seeds if (group, cond, s, lang) in T}

    # ---- article bootstrap for every model (test-set uncertainty only)
    for r in rows:
        lo, hi = st.document_bootstrap_delta(base[r["eval_language"]], data[(r["group"], r["condition"], r["seed"],
                                             r["eval_language"])], docs, args.n_boot, seed=0)
        r["T_article_ci95_low"], r["T_article_ci95_high"] = lo, hi

    # ---- E1: transfer matrices
    conds = [("A", l) for l in LANGS] + [("B", "multi"), ("C", "shuffled_multi")]
    matrix = {}
    for g, c in conds:
        for l in LANGS:
            v = tvals(g, c, l)
            if v:
                matrix[f"{g}|{c}|{l}"] = {"seeds": sorted(v), **st.seed_stats([v[s] for s in sorted(v)])}

    def paired(a, b, label, key="T"):
        common = sorted(set(a) & set(b))
        diffs = [a[s] - b[s] for s in common]
        res = st.seed_stats(diffs) if len(diffs) > 1 else {
            "n_seeds": len(diffs), "per_seed": diffs, "mean": float(diffs[0]) if diffs else None}
        return {"comparison": label, "seeds": common, **res}

    tests = {}
    # E2 matched exposure: multi(L) - L-only(L)
    tests["E2_matched_exposure"] = holm_family([paired(tvals("B", "multi", l), tvals("A", l, l),
                                                       f"multi - {l}-only on {l}") for l in LANGS])
    # E3 control-adjusted multilingual gain
    tests["E3_multi_minus_control"] = holm_family([paired(tvals("B", "multi", l), tvals("C", "shuffled_multi", l),
                                                          f"multi - shuffled control on {l}") for l in LANGS])
    # E4 control gain itself
    e4 = []
    for l in LANGS:
        v = tvals("C", "shuffled_multi", l)
        e4.append({"comparison": f"shuffled control gain on {l}", "seeds": sorted(v), **st.seed_stats([v[s] for s in sorted(v)])})
    tests["E4_control_gain"] = holm_family(e4)
    # E5 directed monolingual transfer and its control-adjusted form
    e5, e5adj = [], []
    for a in LANGS:
        for b in LANGS:
            if a == b:
                continue
            v = tvals("A", a, b)
            e5.append({"comparison": f"{a}-only -> {b}", "seeds": sorted(v), **st.seed_stats([v[s] for s in sorted(v)])})
            e5adj.append(paired(v, tvals("C", "shuffled_multi", b), f"{a}-only -> {b} minus control gain on {b}"))
    tests["E5_directed_transfer"] = holm_family(e5)
    tests["E5_directed_transfer_minus_control"] = holm_family(e5adj)
    # descriptive ratios: cross-language transfer relative to the target's own-language gain
    ratios = {}
    for a in LANGS:
        for b in LANGS:
            if a != b:
                num, den = tvals("A", a, b), tvals("A", b, b)
                common = sorted(set(num) & set(den))
                rs = [num[s] / den[s] for s in common]
                ratios[f"{a}->{b}"] = {"per_seed": rs, "mean": float(np.mean(rs)) if rs else None,
                                       "sd": float(np.std(rs, ddof=1)) if len(rs) > 1 else None}

    # ---- per-seed article bootstrap of the E2/E3 paired differences (test-set uncertainty)
    boot_pairs = {}
    for name, ga, ca, gb_fn in (("E2", "B", "multi", lambda l: ("A", l)), ("E3", "B", "multi", lambda l: ("C", "shuffled_multi"))):
        for l in LANGS:
            gb, cb = gb_fn(l)
            for s in SEEDS:
                ka, kb = (ga, ca, s, l), (gb, cb, s, l)
                if ka in data and kb in data:
                    # BPB(b) - BPB(a): positive = model a better
                    lo, hi = st.document_bootstrap_delta(data[kb], data[ka], docs, args.n_boot, seed=0)
                    boot_pairs[f"{name}|{l}|{s}"] = {"diff": st.paired_corpus_delta(data[kb], data[ka]),
                                                     "ci95_low": lo, "ci95_high": hi}

    # ---- robustness
    robust = {}
    for key in ("T_excluding_first_token", "T_mean_sentence"):
        robust[key] = {
            "E2": holm_family([paired(tvals("B", "multi", l, key), tvals("A", l, l, key), f"multi - {l}-only on {l}") for l in LANGS]),
            "E3": holm_family([paired(tvals("B", "multi", l, key), tvals("C", "shuffled_multi", l, key),
                                      f"multi - control on {l}") for l in LANGS]),
            "E4": [{"comparison": f"control gain on {l}", **st.seed_stats(list(tvals("C", "shuffled_multi", l, key).values()))}
                   for l in LANGS]}
    loso = {}
    for drop in SEEDS:
        keep = tuple(s for s in SEEDS if s != drop)
        loso[str(drop)] = {
            "E2": {l: paired(tvals("B", "multi", l, seeds=keep), tvals("A", l, l, seeds=keep), "")["mean"] for l in LANGS},
            "E3": {l: paired(tvals("B", "multi", l, seeds=keep), tvals("C", "shuffled_multi", l, seeds=keep), "")["mean"]
                   for l in LANGS}}
    robust["leave_one_seed_out_means"] = loso
    subsets = {"phase5_seeds_42_123_2026": (42, 123, 2026), "new_seeds_7_3407": (7, 3407)}
    robust["seed_subsets"] = {
        name: {"E2": {l: paired(tvals("B", "multi", l, seeds=ss), tvals("A", l, l, seeds=ss), "")["mean"]
                      for l in LANGS},
               "E3": {l: paired(tvals("B", "multi", l, seeds=ss), tvals("C", "shuffled_multi", l, seeds=ss), "")["mean"]
                      for l in LANGS}}
        for name, ss in subsets.items()}

    # ---- E6: equal-total-token comparison (Phase 5), from the persisted Phase 5 matrix
    p5 = json.loads((ROOT / "reports/phase5/transfer_matrix.json").read_text())["cells"]
    e6 = []
    for l in LANGS:
        a = dict(zip(p5[f"final|multi|{l}"]["seeds"], p5[f"final|multi|{l}"]["delta"]["per_seed"]))
        b = dict(zip(p5[f"final|{l}|{l}"]["seeds"], p5[f"final|{l}|{l}"]["delta"]["per_seed"]))
        e6.append(paired(a, b, f"Phase 5 200k: multi - {l}-only on {l} (equal total tokens)"))
    tests["E6_equal_total_tokens_phase5"] = holm_family(e6)

    # ---- write
    args.out.mkdir(parents=True)
    (args.out / "figures").mkdir()
    with open(args.out / "transfer_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for stat in ("mean", "sd"):
        with open(args.out / f"transfer_matrix_{stat}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", *LANGS])
            for g, c in conds:
                w.writerow([f"{g}:{c}", *[matrix.get(f"{g}|{c}|{l}", {}).get(stat) for l in LANGS]])
    flat = []
    for fam, rs in tests.items():
        for r in rs:
            flat.append({"family": fam, "comparison": r["comparison"], "n_seeds": r.get("n_seeds"),
                         "mean": r.get("mean"), "sd": r.get("sd"), "ci95_low": r.get("ci95_low"),
                         "ci95_high": r.get("ci95_high"), "t": r.get("t"), "p_two_sided": r.get("p_two_sided"),
                         "p_holm": r.get("p_holm"), "cohens_dz": r.get("cohens_dz"),
                         "per_seed": json.dumps(r.get("per_seed"))})
    with open(args.out / "paired_tests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader(); w.writerows(flat)
    result = {"metric": "corpus BPB on FLORES-200 devtest; T = BPB(base) - BPB(model), positive = improvement",
              "base_corpus_bpb": base_bpb, "base_corpus_bpb_excluding_first_token": base_bpb_x1,
              "checks": checks, "missing": missing, "matrix": matrix, "tests": tests,
              "cross_to_own_ratio": ratios, "article_bootstrap_paired": boot_pairs, "robustness": robust,
              "n_boot": args.n_boot, "unit_of_inference": "training seed (n = 5 unless stated)",
              "multiple_comparisons": "Holm within each family (3 languages, or 6 directed pairs)"}
    (args.out / "final_statistics.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    make_figures(args.out / "figures", matrix, tests, T, conds)
    print("checks:", json.dumps(checks)[:600])
    for fam in ("E2_matched_exposure", "E3_multi_minus_control", "E4_control_gain", "E6_equal_total_tokens_phase5"):
        for r in tests[fam]:
            print(fam, r["comparison"], {k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k))
                                         for k in ("mean", "sd", "ci95_low", "ci95_high", "p_two_sided", "p_holm")})
    print("Saved:", args.out)
    return 0


def make_figures(fig_dir, matrix, tests, T, conds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [f"{g}:{c}" for g, c in conds]
    M = np.array([[matrix.get(f"{g}|{c}|{l}", {}).get("mean", np.nan) for l in LANGS] for g, c in conds])
    S = np.array([[matrix.get(f"{g}|{c}|{l}", {}).get("sd", np.nan) for l in LANGS] for g, c in conds])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(M, cmap="viridis")
    ax.set_xticks(range(3), [l.upper() for l in LANGS]); ax.set_yticks(range(len(names)), names)
    for i in range(M.shape[0]):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.3f}\n±{S[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xlabel("evaluation language"); ax.set_title("BPB gain over base (mean ± SD over seeds)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(fig_dir / "transfer_matrix_mean.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, l in zip(axes, LANGS):
        groups = [("A", l, f"{l.upper()}-only"), ("B", "multi", "multi"), ("C", "shuffled_multi", "shuffled ctrl")]
        for x, (g, c, lab) in enumerate(groups):
            v = [T[(g, c, s, l)]["T"] for s in SEEDS if (g, c, s, l) in T]
            ax.scatter([x] * len(v), v, s=18)
            if v:
                ax.hlines(np.mean(v), x - 0.25, x + 0.25, color="k")
        ax.set_xticks(range(3), [lab for *_, lab in groups]); ax.set_title(f"evaluated on {l.upper()}")
        ax.set_ylabel("BPB gain over base")
    fig.tight_layout(); fig.savefig(fig_dir / "matched_exposure_and_control.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
