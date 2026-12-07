#!/usr/bin/env python3
"""Phase 7 representation-geometry analysis (CKA) for base and Phase 5 adapters.

Inputs: base representations (results/phase4_repaired/representations/
flores_dev_n997) and adapter representations (results/phase7/representations/
<condition>/seed_<seed>/), all from the repaired extractor on the same 997
FLORES-dev sentences (mean pooling over text tokens, FP32).

Per run and per hidden state (0 = embeddings ... 36 = final norm):
  1. cross-language CKA inside the adapter model (EN-HI, EN-BN, HI-BN);
  2. change in cross-language CKA relative to the base model (adapter - base),
     with a paired FLORES-document bootstrap (the same resampling weights are
     applied to base and adapter, so the interval reflects sentence sampling
     only, NOT training-seed variation);
  3. base-vs-adapter CKA for the same language (how much fine-tuning moved
     the representation geometry; 1 = unchanged up to rotation/scale).
Across seeds: mean, SD and n per condition (seed is the unit of replication).

Estimators: linear CKA with centred Gram matrices (Kornblith et al. 2019),
HSIC in float64; debiased CKA (unbiased HSIC, Song et al. 2012 / Nguyen et al.
2021) reported as a point estimate.  The within-run permutation null
(max-T FWER over layers x pairs) is produced by scripts/phase4_repaired/
compute_cka.py, which this script calls for every run (--within).

Sensitivity (--exclude-dims): linear CKA is dominated by any hidden dimension
with a very large variance.  Qwen3-4B has such outlier channels (e.g. dimension
4 at hidden states 17-35, driven by a handful of sentences).  --exclude-dims
removes the listed hidden dimensions from every representation (base and
adapters alike) before any Gram matrix is formed.  Choose them from the BASE
model only (scripts/phase7/outlier_dimensions.py), never from adapter results.

CKA is descriptive.  It does not establish that representation similarity
causes transfer.

Outputs go to a NEW directory (default results/phase7/cka/analysis_<n_runs>runs);
existing outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from p7_common import (BASE_REPRESENTATIONS, LANGS, PAIRS, PHASE7_RESULTS, ROOT, relative,
                       sha256_file)
import cka_lib as ck
from p4r_common import (abandon_output_dir, environment_info, finalize_output_dir, git_info,
                        new_output_dir, utc_now, write_json)

LAYER_BANDS = {"embeddings": (0, 0), "early": (1, 9), "middle": (10, 27), "late": (28, 36)}


class AlignmentError(RuntimeError):
    pass


def load_rep_dir(rep_dir):
    rep_dir = Path(rep_dir)
    meta = json.loads((rep_dir / "metadata.json").read_text(encoding="utf-8"))
    for fname, info in meta["artifacts"].items():
        if fname.endswith(".jsonl") and sha256_file(rep_dir / fname) != info["sha256"]:
            raise AlignmentError(f"{rep_dir / fname}: hash differs from metadata")
    reps = {l: np.load(rep_dir / f"{l}.npy", mmap_mode="r") for l in LANGS}
    for l in LANGS:
        if list(reps[l].shape) != meta["array_shape"]:
            raise AlignmentError(f"{rep_dir}/{l}.npy shape {reps[l].shape} != {meta['array_shape']}")
    sentences = [json.loads(x) for x in open(rep_dir / "sentences.jsonl", encoding="utf-8")]
    return meta, reps, sentences


def check_alignment(base, run, run_dir):
    bmeta, _, bsent = base
    rmeta, _, rsent = run
    keys = ("flores_row", "flores_id", "document")
    if [tuple(s[k] for k in keys) for s in bsent] != [tuple(s[k] for k in keys) for s in rsent]:
        raise AlignmentError(f"{run_dir}: sentences differ from the base representations")
    for k in ("array_shape", "pooling", "max_length", "model_revision", "pooling_dtype"):
        if bmeta.get(k) != rmeta.get(k):
            raise AlignmentError(f"{run_dir}: metadata field {k!r} differs from base "
                                 f"({bmeta.get(k)!r} vs {rmeta.get(k)!r})")


def layer_matrix(reps, lang, layer, keep=None):
    x = np.asarray(reps[lang][:, layer, :], dtype=np.float32)
    return x if keep is None else x[:, keep]


def layer_gram(reps, lang, layer, context, keep=None):
    x = ck.validate_matrix(layer_matrix(reps, lang, layer, keep), lang, context)
    return ck.gram(x)


def keep_mask(n_dims, exclude):
    """Boolean mask of hidden dimensions to keep (None when nothing is excluded)."""
    if not exclude:
        return None
    bad = [d for d in exclude if not 0 <= d < n_dims]
    if bad:
        raise ValueError(f"--exclude-dims out of range [0, {n_dims}): {bad}")
    keep = np.ones(n_dims, dtype=bool)
    keep[list(exclude)] = False
    return keep


def analyse_run(base, run, W, label, keep=None):
    """Return per-layer rows for one adapter run."""
    _, breps, _ = base
    rmeta, rreps, _ = run
    n_states = rmeta["array_shape"][1]
    cross, change, same = [], [], []
    for layer in range(n_states):
        ctx = f"{label} hidden state {layer}"
        kb = {l: layer_gram(breps, l, layer, ctx + " base", keep) for l in LANGS}
        ka = {l: layer_gram(rreps, l, layer, ctx, keep) for l in LANGS}
        cb = {l: ck.center_gram(kb[l]) for l in LANGS}
        ca = {l: ck.center_gram(ka[l]) for l in LANGS}
        for a, b in PAIRS:
            base_pt = ck.cka_from_centered(cb[a], cb[b])
            ad_pt = ck.cka_from_centered(ca[a], ca[b])
            base_bs = ck.bootstrap_cka(kb[a], kb[b], W)
            ad_bs = ck.bootstrap_cka(ka[a], ka[b], W)
            ad_ci = ck.percentile_interval(ad_bs)
            d_ci = ck.percentile_interval(ad_bs - base_bs)
            cross.append({"hidden_state": layer, "pair": f"{a}_{b}", "linear_cka": ad_pt,
                          "ci95_low": ad_ci[0], "ci95_high": ad_ci[1],
                          "debiased_cka": ck.debiased_cka_from_grams(ka[a], ka[b])})
            change.append({"hidden_state": layer, "pair": f"{a}_{b}", "base_cka": base_pt,
                           "adapter_cka": ad_pt, "change": ad_pt - base_pt,
                           "change_ci95_low": d_ci[0], "change_ci95_high": d_ci[1],
                           "ci_excludes_zero": bool(d_ci[0] > 0 or d_ci[1] < 0)})
        for l in LANGS:
            s_bs = ck.bootstrap_cka(kb[l], ka[l], W)
            ci = ck.percentile_interval(s_bs)
            same.append({"hidden_state": layer, "language": l,
                         "linear_cka_base_vs_adapter": ck.cka_from_centered(cb[l], ca[l]),
                         "ci95_low": ci[0], "ci95_high": ci[1],
                         "debiased_cka_base_vs_adapter": ck.debiased_cka_from_grams(kb[l], ka[l])})
    return cross, change, same


def sanity_checks(base, run, layers=None, keep=None):
    """Numerical checks on real data: self-similarity, symmetry, centring."""
    _, breps, _ = base
    rmeta, rreps, _ = run
    last = rmeta["array_shape"][1] - 1
    layers = layers or sorted({0, last // 2, last})
    out = []
    for layer in layers:
        x = layer_matrix(breps, "en", layer, keep)
        y = layer_matrix(rreps, "hi", layer, keep)
        kc = ck.center_gram(ck.gram(x))
        out.append({"hidden_state": layer,
                    "self_cka": ck.linear_cka(x, x),
                    "symmetry_abs_diff": abs(ck.linear_cka(x, y) - ck.linear_cka(y, x)),
                    "centred_gram_max_abs_row_sum": float(np.abs(kc.sum(axis=1)).max()
                                                          / max(np.abs(kc).max(), 1e-300))})
    return out


def band_of(layer):
    for name, (lo, hi) in LAYER_BANDS.items():
        if lo <= layer <= hi:
            return name
    return "other"


def seed_summary(rows, key_fields, value_field):
    """Aggregate rows (each tagged with condition and seed) across seeds."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in key_fields), []).append(r[value_field])
    out = []
    for key, vals in sorted(groups.items()):
        v = np.asarray(vals, dtype=np.float64)
        out.append({**dict(zip(key_fields, key)), "n_seeds": len(v), "mean": float(v.mean()),
                    "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                    "min": float(v.min()), "max": float(v.max()),
                    "n_positive": int((v > 0).sum()), "n_negative": int((v < 0).sum())})
    return out


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def discover_runs(rep_root):
    runs = []
    for cond_dir in sorted(Path(rep_root).glob("*")):
        for seed_dir in sorted(cond_dir.glob("seed_*")):
            if (seed_dir / "metadata.json").is_file() and ".staging" not in seed_dir.name:
                runs.append((cond_dir.name, int(seed_dir.name.split("_")[1]), seed_dir))
    return runs


def plot_changes(summary_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = sorted({r["condition"] for r in summary_rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (a, b) in zip(axes, PAIRS):
        for c in conds:
            rs = sorted([r for r in summary_rows if r["condition"] == c and r["pair"] == f"{a}_{b}"],
                        key=lambda r: r["hidden_state"])
            x = [r["hidden_state"] for r in rs]
            m = np.array([r["mean"] for r in rs])
            sd = np.array([r["sd"] or 0.0 for r in rs])
            ax.plot(x, m, label=c)
            ax.fill_between(x, m - sd, m + sd, alpha=0.2)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{a.upper()}-{b.upper()}: CKA(adapter) - CKA(base)")
        ax.set_xlabel("hidden state")
    axes[0].set_ylabel("change in linear CKA (mean ± SD over seeds)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", type=Path, default=BASE_REPRESENTATIONS)
    ap.add_argument("--rep-root", type=Path, default=PHASE7_RESULTS / "representations")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed (shared by all runs).")
    ap.add_argument("--within", action="store_true",
                    help="Also run compute_cka.py (permutation null, cross-layer) for every run.")
    ap.add_argument("--exclude-dims", default="",
                    help="Comma-separated hidden dimensions removed before CKA (sensitivity analysis; "
                         "choose them from the base model with outlier_dimensions.py).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    exclude = sorted({int(x) for x in args.exclude_dims.split(",") if x.strip()})
    if exclude and args.within:
        raise SystemExit("--within runs compute_cka.py on all dimensions; do not combine it with --exclude-dims.")
    t0 = time.time()
    base = load_rep_dir(args.base_dir)
    runs = discover_runs(args.rep_root)
    if not runs:
        raise SystemExit(f"No adapter representation directories under {args.rep_root}")
    for cond, seed, d in runs:
        check_alignment(base, load_rep_dir(d), d)
    keep = keep_mask(base[0]["array_shape"][2], exclude)
    suffix = f"_excl_dims_{'_'.join(map(str, exclude))}" if exclude else ""
    out_final = (args.output_dir or PHASE7_RESULTS / "cka" / f"analysis_{len(runs)}runs{suffix}").resolve()
    print(json.dumps({"base": relative(args.base_dir), "runs": [[c, s, relative(d)] for c, s, d in runs],
                      "excluded_hidden_dims": exclude, "output": relative(out_final)}, indent=2))
    if args.dry_run:
        return 0
    staging = new_output_dir(out_final)
    try:
        n = base[0]["array_shape"][0]
        groups = [s["document"] for s in base[2]]
        W = ck.bootstrap_weights(n, args.n_boot, np.random.default_rng(args.seed), groups)
        cross_all, change_all, same_all, sanity, provenance = [], [], [], [], []
        for cond, seed, d in runs:
            run = load_rep_dir(d)
            cross, change, same = analyse_run(base, run, W, f"{cond}/seed_{seed}", keep)
            tag = {"condition": cond, "seed": seed}
            cross_all += [{**tag, **r} for r in cross]
            change_all += [{**tag, "band": band_of(r["hidden_state"]), **r} for r in change]
            same_all += [{**tag, **r} for r in same]
            sanity += [{**tag, **r} for r in sanity_checks(base, run, keep=keep)]
            adapter = run[0].get("adapter") or {}
            provenance.append({**tag, "representation_dir": relative(d),
                               "adapter_dir": relative(adapter.get("adapter_dir", "")),
                               "adapter_model_sha256": adapter.get("adapter_model_sha256"),
                               "representation_sha256": {k: v["sha256"] for k, v in run[0]["artifacts"].items()}})
            print(f"{cond}/seed_{seed}: done ({time.time() - t0:.0f}s)", flush=True)
            if args.within:
                import compute_cka
                within = PHASE7_RESULTS / "cka" / "within" / cond / f"seed_{seed}"
                if not within.exists():
                    compute_cka.main(["--rep-dir", str(d), "--output-dir", str(within),
                                      "--n-boot", str(args.n_boot), "--seed", str(args.seed)])
        change_summary = seed_summary(change_all, ("condition", "pair", "hidden_state"), "change")
        band_rows = []
        for r in change_all:
            band_rows.append({"condition": r["condition"], "seed": r["seed"], "pair": r["pair"],
                              "band": r["band"], "change": r["change"]})
        band_means = {}
        for r in band_rows:
            band_means.setdefault((r["condition"], r["seed"], r["pair"], r["band"]), []).append(r["change"])
        band_seed = [{"condition": k[0], "seed": k[1], "pair": k[2], "band": k[3], "change": float(np.mean(v))}
                     for k, v in band_means.items()]
        band_summary = seed_summary(band_seed, ("condition", "pair", "band"), "change")
        same_summary = seed_summary(same_all, ("condition", "language", "hidden_state"),
                                    "linear_cka_base_vs_adapter")
        write_csv(staging / "cross_language_cka_adapter.csv", cross_all)
        write_csv(staging / "cross_language_cka_change.csv", change_all)
        write_csv(staging / "cross_language_cka_change_seed_summary.csv", change_summary)
        write_csv(staging / "cross_language_cka_change_by_band.csv", band_summary)
        write_csv(staging / "base_vs_adapter_cka.csv", same_all)
        write_csv(staging / "base_vs_adapter_cka_seed_summary.csv", same_summary)
        write_csv(staging / "numerical_sanity_checks.csv", sanity)
        plot_changes(change_summary, staging / "cka_change_by_layer.png")
        write_json(staging / "summary.json", {
            "created_utc": utc_now(), "elapsed_seconds": time.time() - t0, "argv": sys.argv,
            "base_representations": relative(args.base_dir),
            "base_representation_sha256": {k: v["sha256"] for k, v in base[0]["artifacts"].items()},
            "n_sentences": n, "n_documents": len(set(groups)), "n_hidden_states": base[0]["array_shape"][1],
            "excluded_hidden_dims": exclude,
            "n_dims_used": int(keep.sum()) if keep is not None else base[0]["array_shape"][2],
            "estimators": {"linear_cka": "centred Gram matrices, float64 HSIC",
                           "debiased_cka": "unbiased HSIC (point estimate only)",
                           "bootstrap": f"{args.n_boot} FLORES-document resamples, seed {args.seed}, "
                                        "identical weights for base and every adapter (paired)"},
            "uncertainty_note": "Bootstrap intervals reflect sentence/document sampling only. "
                                "Training-seed variation is summarised separately (mean, SD, n_seeds).",
            "layer_bands": LAYER_BANDS, "runs": provenance,
            "band_summary": band_summary,
            "max_sanity": {"self_cka_min": min(r["self_cka"] for r in sanity),
                           "symmetry_abs_diff_max": max(r["symmetry_abs_diff"] for r in sanity),
                           "centred_row_sum_rel_max": max(r["centred_gram_max_abs_row_sum"] for r in sanity)},
            "environment": environment_info(), "git": git_info()})
        finalize_output_dir(staging, out_final)
    except BaseException:
        abandon_output_dir(staging)
        raise
    print(f"Saved: {out_final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
