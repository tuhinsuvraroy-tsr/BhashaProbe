#!/usr/bin/env python3
"""Layer-wise CKA with bootstrap CIs and a permutation null (repaired Phase 4).

Input: a directory written by extract_representations.py (hashes verified).
For every hidden state and language pair (EN-HI, EN-BN, HI-BN):
  * linear CKA (float64) and bias-corrected (debiased) linear CKA;
  * 95% percentile bootstrap CI of linear CKA, resampling FLORES documents
    (default) or sentences, with the same resamples for all layers/pairs so
    pair differences have paired CIs;
  * permutation null (rows of the second language permuted): null mean and
    95th percentile, one-sided p-value, and max-T FWER-adjusted p-value over
    all layer x pair units;
  * diagnostics: top-1 feature variance share per language.
Cross-layer CKA matrices are point estimates only.

Cost: dominated by permutations, roughly n_perm x layers x n^2 operations
(n=997, 37 states, 1000 permutations: several minutes on a laptop CPU).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

import cka_lib as ck
from p4r_common import (DEFAULT_OUTPUT_ROOT, LANGS, abandon_output_dir, environment_info,
                        finalize_output_dir, git_info, new_output_dir, read_jsonl,
                        sha256_file, utc_now, write_json)

PAIRS = [("en", "hi"), ("en", "bn"), ("hi", "bn")]
H0_TEXT = ("H0: no row-wise correspondence between the two languages' representations "
           "(rows of the second language exchangeable). Rejecting H0 shows alignment above "
           "chance; it does not show that one pair is more similar than another.")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=1000,
                    help="0 disables the permutation test.")
    ap.add_argument("--bootstrap-unit", choices=["document", "sentence"], default="document")
    ap.add_argument("--seed", type=int, default=0, help="Resampling RNG seed.")
    ap.add_argument("--no-cross-layer", action="store_true")
    return ap.parse_args(argv)


def verify_representations(rep_dir):
    meta = json.loads((rep_dir / "metadata.json").read_text(encoding="utf-8"))
    for fname, info in meta["artifacts"].items():
        actual = sha256_file(rep_dir / fname)
        if actual != info["sha256"]:
            raise RuntimeError(f"{fname}: hash {actual} != metadata {info['sha256']}")
    reps = {l: np.load(rep_dir / f"{l}.npy", mmap_mode="r") for l in LANGS}
    shapes = {tuple(r.shape) for r in reps.values()}
    if len(shapes) != 1 or tuple(meta["array_shape"]) not in shapes:
        raise RuntimeError(f"Representation shapes inconsistent: {shapes}")
    sentences = read_jsonl(rep_dir / "sentences.jsonl")
    if len(sentences) != meta["n_examples"]:
        raise RuntimeError("sentences.jsonl length differs from metadata.")
    return meta, reps, sentences


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    rep_dir = args.rep_dir.resolve()
    meta, reps, sentences = verify_representations(rep_dir)
    n, n_states, d = meta["array_shape"]
    out_final = (args.output_dir or DEFAULT_OUTPUT_ROOT / "cka" / rep_dir.name).resolve()
    staging = new_output_dir(out_final)
    try:
        rng = np.random.default_rng(args.seed)
        groups = ([s["document"] for s in sentences] if args.bootstrap_unit == "document"
                  else None)
        if groups is not None and any(g is None for g in groups):
            raise ValueError("Document ids missing; use --bootstrap-unit sentence.")
        W = ck.bootstrap_weights(n, args.n_boot, rng, groups)
        perms = [rng.permutation(n) for _ in range(args.n_perm)]

        kc = {l: [] for l in LANGS}
        kc_norm = {l: [] for l in LANGS}
        point = np.zeros((n_states, len(PAIRS)))
        debiased = np.zeros((n_states, len(PAIRS)))
        boot = np.zeros((n_states, len(PAIRS), args.n_boot))
        top1 = np.zeros((n_states, len(LANGS)))
        for layer in range(n_states):
            k = {}
            for li, lang in enumerate(LANGS):
                x = ck.validate_matrix(np.asarray(reps[lang][:, layer, :], dtype=np.float32),
                                       f"{lang}", context=f"hidden state {layer}")
                top1[layer, li] = ck.top_variance_share(x)
                k[lang] = ck.gram(x)
                c = ck.center_gram(k[lang])
                ck._check_degenerate(c, k[lang], lang, f"hidden state {layer}")
                kc[lang].append(c)
                kc_norm[lang].append(float(np.linalg.norm(c)))
            for pi, (a, b) in enumerate(PAIRS):
                point[layer, pi] = ck.cka_from_centered(kc[a][layer], kc[b][layer])
                debiased[layer, pi] = ck.debiased_cka_from_grams(k[a], k[b])
                boot[layer, pi] = ck.bootstrap_cka(k[a], k[b], W)
            print(f"hidden state {layer}: CKA " +
                  ", ".join(f"{a}-{b}={point[layer, i]:.4f}" for i, (a, b) in enumerate(PAIRS)))

        cross = {}
        if not args.no_cross_layer:
            for a, b in PAIRS:
                m = np.zeros((n_states, n_states))
                for i in range(n_states):
                    for j in range(n_states):
                        m[i, j] = (np.vdot(kc[a][i], kc[b][j]) /
                                   (kc_norm[a][i] * kc_norm[b][j]))
                cross[f"{a}_{b}"] = m

        null = None
        p_raw = p_maxt = None
        if args.n_perm > 0:
            null = np.zeros((args.n_perm, n_states, len(PAIRS)))
            for pi_, perm in enumerate(perms):
                idx = ck.permutation_flat_index(perm)
                for layer in range(n_states):
                    hi_p = kc["hi"][layer].ravel()[idx]
                    bn_p = kc["bn"][layer].ravel()[idx]
                    en = kc["en"][layer].ravel()
                    null[pi_, layer, 0] = np.dot(en, hi_p) / (kc_norm["en"][layer] * kc_norm["hi"][layer])
                    null[pi_, layer, 1] = np.dot(en, bn_p) / (kc_norm["en"][layer] * kc_norm["bn"][layer])
                    null[pi_, layer, 2] = np.dot(kc["hi"][layer].ravel(), bn_p) / (
                        kc_norm["hi"][layer] * kc_norm["bn"][layer])
                if (pi_ + 1) % 100 == 0:
                    print(f"permutations: {pi_ + 1}/{args.n_perm} ({time.time() - t0:.0f}s)")
            p_raw, p_maxt = ck.permutation_pvalues(point.ravel(),
                                                   null.reshape(args.n_perm, -1))
            p_raw = p_raw.reshape(n_states, len(PAIRS))
            p_maxt = p_maxt.reshape(n_states, len(PAIRS))

        # ---- outputs ----
        rows = []
        for layer in range(n_states):
            for pi, (a, b) in enumerate(PAIRS):
                ci = ck.percentile_interval(boot[layer, pi])
                row = {"hidden_state": layer, "pair": f"{a}_{b}",
                       "linear_cka": point[layer, pi], "ci95_low": ci[0], "ci95_high": ci[1],
                       "debiased_cka": debiased[layer, pi],
                       "top1_var_share_first": top1[layer, LANGS.index(a)],
                       "top1_var_share_second": top1[layer, LANGS.index(b)]}
                if null is not None:
                    row.update({"null_mean": float(null[:, layer, pi].mean()),
                                "null_q95": float(np.quantile(null[:, layer, pi], 0.95)),
                                "cka_minus_null_mean": float(point[layer, pi] - null[:, layer, pi].mean()),
                                "p_one_sided": float(p_raw[layer, pi]),
                                "p_maxT_fwer": float(p_maxt[layer, pi]),
                                "reject_h0_fwer_0.05": bool(p_maxt[layer, pi] <= 0.05)})
                rows.append(row)
        diff_rows = []
        for (i1, p1), (i2, p2) in itertools.combinations(list(enumerate(PAIRS)), 2):
            for layer in range(n_states):
                diffs = boot[layer, i1] - boot[layer, i2]
                ci = ck.percentile_interval(diffs)
                diff_rows.append({"hidden_state": layer,
                                  "contrast": f"{'_'.join(p1)} minus {'_'.join(p2)}",
                                  "difference": point[layer, i1] - point[layer, i2],
                                  "ci95_low": ci[0], "ci95_high": ci[1],
                                  "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0)})

        with open(staging / "same_layer_cka.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(staging / "pair_differences.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(diff_rows[0]))
            w.writeheader()
            w.writerows(diff_rows)
        for key, m in cross.items():
            np.save(staging / f"cross_layer_cka_{key}.npy", m)
        np.save(staging / "bootstrap_samples.npy", boot.astype(np.float32))
        if null is not None:
            np.save(staging / "permutation_null.npy", null.astype(np.float32))

        summary = {
            "created_utc": utc_now(),
            "sample_size_n": n, "n_hidden_states": n_states, "representation_dim_d": d,
            "pairs": [f"{a}_{b}" for a, b in PAIRS],
            "similarity_dtype": "float64 (representations pooled in float32)",
            "bootstrap": {"n_boot": args.n_boot, "unit": args.bootstrap_unit,
                          "n_units": len(set(groups)) if groups else n,
                          "interval": "95% percentile", "seed": args.seed,
                          "shared_across_layers_and_pairs": True},
            "permutation": ({"n_perm": args.n_perm, "h0": H0_TEXT,
                             "statistic": "linear CKA, one-sided (greater)",
                             "multiplicity": f"single-step max-T over {n_states * len(PAIRS)} "
                                             "layer x pair units (FWER)",
                             "limitation": "Sentences from the same FLORES document are not "
                                           "fully exchangeable; p-values may be optimistic."}
                            if args.n_perm else None),
            "pair_differences": "paired bootstrap CIs; descriptive, not multiplicity-corrected",
            "debiased_cka": "unbiased-HSIC CKA point estimates (no CI: duplicated rows from "
                            "resampling bias the unbiased estimator)",
            "mean_over_layers": {f"{a}_{b}": {"linear_cka": float(point[:, i].mean()),
                                              "debiased_cka": float(np.nanmean(debiased[:, i]))}
                                 for i, (a, b) in enumerate(PAIRS)},
            "per_layer": rows,
        }
        write_json(staging / "summary.json", summary)
        metadata = {"created_utc": utc_now(), "elapsed_seconds": time.time() - t0,
                    "argv": sys.argv, "representation_dir": str(rep_dir),
                    "representation_metadata": {k: meta[k] for k in (
                        "model_id", "model_revision", "model_dtype", "pooling_dtype",
                        "pooling", "format", "n_examples", "n_hidden_states", "hidden_size")},
                    "representation_artifacts": meta["artifacts"],
                    "environment": environment_info(), "git": git_info(), "artifacts": {}}
        for p in sorted(staging.iterdir()):
            if p.is_file():
                metadata["artifacts"][p.name] = {"sha256": sha256_file(p)}
        write_json(staging / "metadata.json", metadata)
        finalize_output_dir(staging, out_final)
    except BaseException:
        abandon_output_dir(staging)
        raise
    print(json.dumps(summary["mean_over_layers"], indent=2))
    print(f"Saved: {out_final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
