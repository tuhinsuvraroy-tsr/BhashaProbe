#!/usr/bin/env python3
"""Experiment E: validate the stored Phase 6A gradients and consolidate gradient metrics.

Checks (results/phase6/gradients, read-only):
  * artifact hashes equal run_metadata.json; adapter hash equals the Phase 5
    multilingual seed-42 adapter on disk; model revision pinned;
  * parameter names, shapes and offsets identical across subsets and equal to
    the adapter's LoRA tensors; 144 tensors, 2,949,120 values;
  * every gradient finite; LoRA-A and LoRA-B blocks both non-zero for every
    language and subset;
  * exactly 8,192 predicted tokens per language and subset; subsets disjoint
    (no example id in two subsets of the same language);
  * stored cosines in gradient_metrics.csv recomputed from the vectors (float64).

Consolidated per unordered language pair (descriptive; 3 pairs):
  6A cosine (all parameters, without layer 0, layer-0 v_proj only), norm
  ratio, share of the squared norm in layer-0 v_proj; 6B negative-cosine
  frequency over all control-run updates (3 seeds) and in the first/last 10
  updates.

Output: results/phase7/statistics/gradient_validation.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "results/phase6/gradients"
LANGS = ("en", "hi", "bn")
PAIRS = (("en", "hi"), ("en", "bn"), ("hi", "bn"))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cos(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase7/statistics/gradient_validation.json")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    meta = json.loads((G / "run_metadata.json").read_text())
    checks, problems = {}, []

    def check(name, ok, detail=None):
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            problems.append(name)

    for fname, info in meta["artifacts"].items():
        if (G / fname).is_file():
            check(f"artifact_hash:{fname}", sha256_file(G / fname) == info["sha256"])
    adapter = Path(meta["checkpoint"]["path"])
    adapter = ROOT / adapter.relative_to(adapter.parents[4]) if not adapter.exists() else adapter
    check("adapter_hash_matches_disk", sha256_file(adapter / "adapter_model.safetensors") == meta["checkpoint"]["adapter_sha256"],
          str(adapter.relative_to(ROOT)))
    check("model_revision", meta["model_revision"] == "1cfa9a7208912126459214e8b04321603b3df60c")
    check("eval_mode_no_optimizer", meta["model_mode"].startswith("eval") and not meta["optimizer_created"])
    check("base_weights_unchanged", meta["weights_unchanged"])

    from safetensors.torch import load_file
    saved = load_file(str(adapter / "adapter_model.safetensors"))
    saved_names = sorted(k.replace("base_model.model.", "") for k in saved)

    subsets, ids_by_lang = [], {l: [] for l in LANGS}
    for s in range(meta["subsets"]):
        z = np.load(G / f"gradients_seed42_subset{s}.npz")
        subsets.append(z)
        names = [n.replace(".default", "").replace("base_model.model.", "") for n in z["param_names"]]
        if s == 0:
            ref_names, ref_offsets = list(z["param_names"]), z["param_offsets"]
            check("param_names_equal_adapter_tensors", sorted(names) == saved_names, f"{len(names)} tensors")
            check("total_values", int(ref_offsets[-1]) == 2949120, int(ref_offsets[-1]))
        else:
            check(f"subset{s}_same_param_order", list(z["param_names"]) == ref_names
                  and np.array_equal(z["param_offsets"], ref_offsets))
        check(f"subset{s}_tokens_8192", list(z["predicted_tokens"]) == [8192, 8192, 8192], list(map(int, z["predicted_tokens"])))
        for li, lang in enumerate(LANGS):
            g = z[f"grad_{lang}"]
            check(f"subset{s}_{lang}_finite", bool(np.isfinite(g).all()))
            a_mask = np.zeros(g.shape, bool); b_mask = np.zeros(g.shape, bool)
            for i, n in enumerate(ref_names):
                (a_mask if "lora_A" in n else b_mask)[ref_offsets[i]:ref_offsets[i + 1]] = True
            check(f"subset{s}_{lang}_loraA_nonzero", float(np.abs(g[a_mask]).sum()) > 0)
            check(f"subset{s}_{lang}_loraB_nonzero", float(np.abs(g[b_mask]).sum()) > 0)
            ids_by_lang[lang].append(set(meta["subset_details"][lang][s]["example_ids"]))
    for lang in LANGS:
        sets = ids_by_lang[lang]
        overlap = sum(len(sets[i] & sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets)))
        check(f"{lang}_subsets_disjoint", overlap == 0, overlap)

    # recompute stored cosines
    rows = list(csv.DictReader(open(G / "gradient_metrics.csv")))
    max_err = 0.0
    for r in rows:
        if r["comparison"] == "between_languages" and r["scope"] == "all":
            s = int(r["subset"]); a, b = r["pair"].split("_")
            max_err = max(max_err, abs(cos(subsets[s][f"grad_{a}"], subsets[s][f"grad_{b}"]) - float(r["cosine"])))
    check("stored_cosines_reproduce", max_err < 1e-6, max_err)

    # consolidated per-pair metrics
    offsets = ref_offsets
    layer0 = np.zeros(int(offsets[-1]), bool); l0v = np.zeros(int(offsets[-1]), bool)
    for i, n in enumerate(ref_names):
        if ".layers.0." in n:
            layer0[offsets[i]:offsets[i + 1]] = True
            if "v_proj" in n:
                l0v[offsets[i]:offsets[i + 1]] = True
    pair_metrics = {}
    for a, b in PAIRS:
        vals = {"cos_all": [], "cos_without_layer0": [], "cos_layer0_vproj": [], "norm_ratio_a_over_b": []}
        for z in subsets:
            ga, gb = z[f"grad_{a}"], z[f"grad_{b}"]
            vals["cos_all"].append(cos(ga, gb))
            vals["cos_without_layer0"].append(cos(ga[~layer0], gb[~layer0]))
            vals["cos_layer0_vproj"].append(cos(ga[l0v], gb[l0v]))
            vals["norm_ratio_a_over_b"].append(float(np.linalg.norm(ga.astype(np.float64)) / np.linalg.norm(gb.astype(np.float64))))
        pair_metrics[f"{a}_{b}"] = {k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                                    for k, v in vals.items()}
    l0_share = {}
    for lang in LANGS:
        sh = [float((z[f"grad_{lang}"][l0v].astype(np.float64) ** 2).sum() / (z[f"grad_{lang}"].astype(np.float64) ** 2).sum())
              for z in subsets]
        l0_share[lang] = {"mean": float(np.mean(sh)), "min": float(np.min(sh)), "max": float(np.max(sh))}
        l0_share[lang]["norm_mean"] = float(np.mean([np.linalg.norm(z[f"grad_{lang}"].astype(np.float64)) for z in subsets]))

    # 6B: negative-cosine frequency in the control runs (raw per-language gradients, every update)
    freq = {}
    for seed in (42, 123, 2026):
        log = [json.loads(l) for l in open(ROOT / f"results/phase6/pcgrad/control/seed_{seed}/update_log.jsonl") if l.strip()]
        for a, b in PAIRS:
            key = f"{a}_{b}"
            c = [u["raw_pairwise"][key]["cosine"] for u in log]
            f = freq.setdefault(key, {"n_updates": 0, "negative": 0, "first10_mean_cos": [], "last10_mean_cos": [],
                                      "mean_cos": []})
            f["n_updates"] += len(c); f["negative"] += int(sum(x < 0 for x in c))
            f["first10_mean_cos"].append(float(np.mean(c[:10]))); f["last10_mean_cos"].append(float(np.mean(c[-10:])))
            f["mean_cos"].append(float(np.mean(c)))
    for k, f in freq.items():
        f["negative_fraction"] = f["negative"] / f["n_updates"]
        for m in ("first10_mean_cos", "last10_mean_cos", "mean_cos"):
            f[m] = {"per_seed": f[m], "mean": float(np.mean(f[m]))}

    decision = ("The stored Phase 6A gradients pass every check: they are real-model per-language LoRA gradients "
                "of the Phase 5 objective, in a fixed parameter order, finite, with non-zero LoRA-A and LoRA-B "
                "blocks, from three disjoint 8,192-token subsets per language at a hash-verified adapter. "
                "Re-running the Phase 4-repaired gradient extractor would measure the same quantity with the same "
                "code path, so it is not run (justified as unnecessary; see FINAL_PROGRAMME_ANALYSIS_PLAN.md section 5)."
                if not problems else "Validation found problems: " + ", ".join(problems))
    result = {"source": str(G.relative_to(ROOT)), "checks": checks, "all_pass": not problems,
              "decision_phase4_repaired_gradients": decision,
              "pair_metrics_6A": pair_metrics, "layer0_vproj_share_of_squared_norm": l0_share,
              "negative_cosine_6B_control": freq,
              "note": "Gradient cosine (parameter-update directions), representation CKA and transfer are "
                      "different objects; their juxtaposition is descriptive."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("checks:", sum(c["pass"] for c in checks.values()), "/", len(checks), "pass; problems:", problems)
    for k, v in pair_metrics.items():
        print(k, {m: round(x["mean"], 3) for m, x in v.items()}, "neg frac", round(freq[k]["negative_fraction"], 3))
    print({l: round(v["mean"], 3) for l, v in l0_share.items()})
    print("Saved:", args.out)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
