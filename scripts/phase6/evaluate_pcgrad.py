#!/usr/bin/env python3
"""Phase 6B evaluation: PCGrad vs control on FLORES-200 devtest.

Subcommands
-----------
evaluate  --method {control,pcgrad} --seed S
    Scores the run's final adapter on the full devtest set with the exact
    Phase 5 scoring function (scripts/phase5/evaluate_transfer.py: score),
    imported read-only.  Writes results/phase6/pcgrad/evaluation/<method>_seed<S>/.

compare   [--seeds 42 123 2026]     (no model needed)
    For every seed with both evaluations: checks fairness (identical initial
    LoRA hash, update plan, data hashes, revision and config apart from the
    method), then reports per language
      * corpus BPB for base (Phase 5), Phase 5 multi, control, pcgrad;
      * Δ_corpus = BPB_control − BPB_pcgrad  (positive = PCGrad better) with a
        FLORES-document bootstrap 95% CI;
      * mean paired per-sentence Δ with a document bootstrap 95% CI
        (a different estimand; reported separately);
      * improvement over base for each method;
    and, across seeds, per-seed values, mean, SD and sign counts, plus training
    dynamics from the update logs (conflict rates, projections, validation).
    Descriptive only: three seeds do not support significance claims.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (HERE, ROOT / "scripts" / "phase4_repaired"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from p4r_common import (abandon_output_dir, environment_info, finalize_output_dir,  # noqa: E402
                        git_info, new_output_dir, norm_text, read_jsonl, sha256_file,
                        utc_now, write_json)

LANGS = ("en", "hi", "bn")
METHODS = ("control", "pcgrad")
RUNS_ROOT = ROOT / "results/phase6/pcgrad"
EVAL_ROOT = RUNS_ROOT / "evaluation"
EVAL_DATA = ROOT / "data/processed/phase5/eval/flores_devtest"
PHASE5_BASE = ROOT / "results/phase5/evaluation/base"
PHASE5_MULTI = ROOT / "results/phase5/evaluation/adapters_full"
FAIRNESS_IGNORED = {"method"}


# ----------------------------------------------------------------------------
# Run discovery and verification
# ----------------------------------------------------------------------------
def load_run(method, seed, runs_root=RUNS_ROOT):
    run_dir = Path(runs_root) / method / f"seed_{seed}"
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    if meta.get("smoke_updates"):
        raise ValueError(f"{run_dir} is a smoke run, not a result.")
    if meta["method"] != method or meta["seed"] != seed:
        raise ValueError(f"{run_dir}: metadata says {meta['method']}/{meta['seed']}.")
    adapter = run_dir / meta["adapter_dir"]
    key = f"{meta['adapter_dir']}/adapter_model.safetensors"
    if sha256_file(adapter / "adapter_model.safetensors") != meta["artifacts"][key]["sha256"]:
        raise ValueError(f"{adapter}: adapter hash differs from run metadata.")
    return run_dir, meta, adapter


def fairness_report(meta_c, meta_p):
    checks = []

    def check(name, a, b):
        checks.append({"check": name, "control": a, "pcgrad": b, "match": a == b})

    stats_c, stats_p = meta_c["training_stats"], meta_p["training_stats"]
    check("seed", meta_c["seed"], meta_p["seed"])
    check("initial_lora_sha256", stats_c["initial_lora_sha256"], stats_p["initial_lora_sha256"])
    check("update_plan_sha256", meta_c["update_plan_sha256"], meta_p["update_plan_sha256"])
    check("data_sha256", meta_c["data_sha256"], meta_p["data_sha256"])
    check("model_revision", meta_c["model_revision"], meta_p["model_revision"])
    check("model_dtype", meta_c["model_dtype"], meta_p["model_dtype"])
    check("optimizer_steps", stats_c["optimizer_steps"], stats_p["optimizer_steps"])
    check("tokens_by_language", stats_c["tokens_by_language"], stats_p["tokens_by_language"])
    check("pcgrad_source_sha256", meta_c["pcgrad_source_sha256"], meta_p["pcgrad_source_sha256"])
    cfg_c = {k: v for k, v in meta_c["config"].items() if k not in FAIRNESS_IGNORED}
    cfg_p = {k: v for k, v in meta_p["config"].items() if k not in FAIRNESS_IGNORED}
    check("config", cfg_c, cfg_p)
    return {"all_match": all(c["match"] for c in checks),
            "mismatches": [c["check"] for c in checks if not c["match"]],
            "checks": [{k: v for k, v in c.items() if k in ("check", "match")} for c in checks]}


# ----------------------------------------------------------------------------
# evaluate
# ----------------------------------------------------------------------------
def load_phase5_scorer():
    path = ROOT / "scripts/phase5/evaluate_transfer.py"
    spec = importlib.util.spec_from_file_location("phase5_evaluate_transfer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, sha256_file(path)


def corpus_metrics(rows):
    nll = sum(r["nll_nats"] for r in rows)
    tok = sum(r["predicted_tokens"] for r in rows)
    byt = sum(r["utf8_bytes"] for r in rows)
    return {"n": len(rows), "total_nll_nats": nll, "predicted_tokens": tok, "utf8_bytes": byt,
            "mean_nll_per_token": nll / max(tok, 1),
            "perplexity": math.exp(min(nll / max(tok, 1), 20)),
            "bits_per_byte": nll / (math.log(2) * max(byt, 1))}


def cmd_evaluate(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from p4r_common import device_and_dtype

    run_dir, meta, adapter = load_run(args.method, args.seed, args.runs_root)
    cfg = meta["config"]
    out_final = Path(args.eval_root) / f"{args.method}_seed{args.seed}"
    rows = {l: read_jsonl(EVAL_DATA / f"{l}.jsonl") for l in LANGS}
    base_texts = {l: [r["text"] for r in read_jsonl(PHASE5_BASE / f"base_{l}_per_example.jsonl")]
                  for l in LANGS}
    for l in LANGS:
        if [r["text"] for r in rows[l]] != base_texts[l]:
            raise ValueError(f"{l}: devtest order differs from the Phase 5 base evaluation.")
    print(json.dumps({"run": str(run_dir), "adapter": str(adapter), "output": str(out_final),
                      "sentences": {l: len(rows[l]) for l in LANGS}}, indent=2))
    if args.dry_run:
        if out_final.exists():
            print(f"NOTE: {out_final} already exists; a real run would refuse.")
        print("Dry run: no model loaded, nothing written.")
        return 0
    scorer, scorer_sha = load_phase5_scorer()
    staging = new_output_dir(out_final)
    try:
        t0 = time.time()
        device, dtype = device_and_dtype(cfg["model"].get("dtype", "auto"))
        tok = AutoTokenizer.from_pretrained(cfg["model"]["id"], revision=cfg["model"]["revision"],
                                            local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model"]["id"], revision=cfg["model"]["revision"], dtype=dtype,
            low_cpu_mem_usage=True, local_files_only=True).to(device)
        model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        summary = {"method": args.method, "seed": args.seed, "adapter": str(adapter),
                   "revision": cfg["model"]["revision"], "device": str(device),
                   "dtype": str(dtype), "max_length": cfg["training"]["max_length"],
                   "languages": {}}
        for lang in LANGS:
            scored = []
            for r in rows[lang]:
                s = scorer.score(model, tok, r["text"], device, cfg["training"]["max_length"])
                if s is None:
                    raise ValueError(f"{lang}: unscorable sentence (refusing to skip silently).")
                scored.append({"text": r["text"], **s})
            with open(staging / f"{lang}_per_example.jsonl", "w", encoding="utf-8") as f:
                for s in scored:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            summary["languages"][lang] = corpus_metrics(scored)
            print(lang, summary["languages"][lang])
        write_json(staging / "summary.json", summary)
        write_json(staging / "metadata.json", {
            "created_utc": utc_now(), "elapsed_seconds": time.time() - t0, "argv": sys.argv,
            "run_dir": str(run_dir), "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
            "phase5_scorer": "scripts/phase5/evaluate_transfer.py:score", "phase5_scorer_sha256": scorer_sha,
            "eval_data_sha256": {l: sha256_file(EVAL_DATA / f"{l}.jsonl") for l in LANGS},
            "environment": environment_info(), "git": git_info()})
        finalize_output_dir(staging, out_final)
    except BaseException:
        abandon_output_dir(staging)
        raise
    print(f"Saved: {out_final}")
    return 0


# ----------------------------------------------------------------------------
# compare
# ----------------------------------------------------------------------------
def flores_documents():
    """Document (URL) id for each devtest position; verified against the
    Phase 5 eval files.  Returns None if alignment cannot be verified."""
    hi = read_jsonl(ROOT / "data/raw/flores200/en-hi/devtest.jsonl")
    bn = read_jsonl(ROOT / "data/raw/flores200/en-bn/devtest.jsonl")
    fields = {"en": ("sentence_eng_Latn", hi), "hi": ("sentence_hin_Deva", hi),
              "bn": ("sentence_ben_Beng", bn)}
    for lang, (field, raw) in fields.items():
        ev = read_jsonl(EVAL_DATA / f"{lang}.jsonl")
        if len(ev) != len(raw) or any(norm_text(a["text"]) != norm_text(b[field])
                                      for a, b in zip(ev, raw)):
            return None
    return [r.get("URL") for r in hi]


def cluster_weights(groups, n_boot, seed):
    from cka_lib import bootstrap_weights

    return bootstrap_weights(len(groups), n_boot, np.random.default_rng(seed),
                             None if groups is None else np.asarray(groups))


def paired_stats(control_rows, pcgrad_rows, weights):
    texts_c = [r["text"] for r in control_rows]
    if texts_c != [r["text"] for r in pcgrad_rows]:
        raise ValueError("Control and PCGrad per-example files are not aligned.")
    nll_c = np.array([r["nll_nats"] for r in control_rows])
    nll_p = np.array([r["nll_nats"] for r in pcgrad_rows])
    byt = np.array([r["utf8_bytes"] for r in control_rows], dtype=np.float64)
    bpb_c = nll_c / (math.log(2) * byt)
    bpb_p = nll_p / (math.log(2) * byt)
    corpus = (nll_c.sum() - nll_p.sum()) / (math.log(2) * byt.sum())
    corpus_boot = ((nll_c - nll_p) @ weights) / (math.log(2) * (byt @ weights))
    per = bpb_c - bpb_p
    per_boot = (per @ weights) / weights.sum(axis=0)
    q = lambda s: [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))]
    return {"corpus_bpb_delta_control_minus_pcgrad": float(corpus),
            "corpus_delta_ci95": q(corpus_boot),
            "mean_per_sentence_delta": float(per.mean()),
            "mean_per_sentence_delta_ci95": q(per_boot),
            "fraction_sentences_pcgrad_better": float(np.mean(per > 0))}


def describe(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if len(v) == 0:
        return None
    return {"per_seed": [float(x) for x in v], "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "n_positive": int((v > 0).sum()), "n_negative": int((v < 0).sum())}


def training_dynamics(run_dir):
    updates = read_jsonl(run_dir / "update_log.jsonl")
    events = [e for e in read_jsonl(run_dir / "training_log.jsonl") if e.get("event") == "validation"]
    out = {"updates": len(updates), "raw_cosine": {}, "conflict_fraction": {}}
    for pair in ("en_hi", "en_bn", "hi_bn"):
        cos = [u["raw_pairwise"][pair]["cosine"] for u in updates if pair in u["raw_pairwise"]]
        out["raw_cosine"][pair] = {"mean": float(np.nanmean(cos)), "min": float(np.nanmin(cos)),
                                   "first_10_mean": float(np.nanmean(cos[:10])),
                                   "last_10_mean": float(np.nanmean(cos[-10:]))}
        out["conflict_fraction"][pair] = float(np.mean([c < 0 for c in cos]))
    out["projections_per_update_mean"] = float(np.mean([u["projection_count"] for u in updates]))
    out["projection_applied"] = bool(updates[0]["projection_applied"]) if updates else None
    fr = [t["removed_fraction_of_norm"] for u in updates if u.get("projection_per_task")
          for t in u["projection_per_task"].values()]
    out["removed_fraction_of_norm_mean"] = float(np.nanmean(fr)) if fr else None
    out["clipped_fraction"] = float(np.mean([u["clipped"] for u in updates]))
    out["validation"] = [{"after_updates": e["after_updates"], "nll": e["validation_nll"]}
                         for e in events]
    return out


def cmd_compare(args):
    docs = flores_documents()
    unit = "document" if docs is not None else "sentence"
    weights = cluster_weights(docs, args.n_boot, args.bootstrap_seed)
    base = {l: read_jsonl(PHASE5_BASE / f"base_{l}_per_example.jsonl") for l in LANGS}
    seeds_done, per_seed = [], {}
    for seed in args.seeds:
        paths = {m: Path(args.eval_root) / f"{m}_seed{seed}" for m in METHODS}
        if not all((p / "summary.json").exists() for p in paths.values()):
            print(f"seed {seed}: evaluation missing for "
                  f"{[m for m, p in paths.items() if not (p / 'summary.json').exists()]}; skipped")
            continue
        (run_c, meta_c, _), (run_p, meta_p, _) = (load_run(m, seed, args.runs_root) for m in METHODS)
        fair = fairness_report(meta_c, meta_p)
        if not fair["all_match"] and not args.allow_unfair:
            raise ValueError(f"seed {seed}: unfair comparison, mismatches {fair['mismatches']}")
        res = {"fairness": fair, "languages": {},
               "training_dynamics": {m: training_dynamics(r) for m, r in
                                     (("control", run_c), ("pcgrad", run_p))}}
        for lang in LANGS:
            rows = {m: read_jsonl(paths[m] / f"{lang}_per_example.jsonl") for m in METHODS}
            if [r["text"] for r in rows["control"]] != [r["text"] for r in base[lang]]:
                raise ValueError(f"seed {seed} {lang}: not aligned with the Phase 5 base evaluation.")
            bpb = {m: corpus_metrics(rows[m])["bits_per_byte"] for m in METHODS}
            bpb["base"] = corpus_metrics(base[lang])["bits_per_byte"]
            p5 = PHASE5_MULTI / f"multi_seed{seed}_final_{lang}_per_example.jsonl"
            bpb["phase5_multi"] = corpus_metrics(read_jsonl(p5))["bits_per_byte"] if p5.exists() else None
            res["languages"][lang] = {
                "bpb": bpb,
                "improvement_over_base": {m: bpb["base"] - bpb[m] for m in METHODS},
                **paired_stats(rows["control"], rows["pcgrad"], weights)}
        per_seed[seed] = res
        seeds_done.append(seed)
    if not seeds_done:
        print("No seed has both control and PCGrad evaluations; nothing to compare.")
        return 1
    across = {lang: {
        "corpus_bpb_delta_control_minus_pcgrad": describe(
            [per_seed[s]["languages"][lang]["corpus_bpb_delta_control_minus_pcgrad"] for s in seeds_done]),
        "mean_per_sentence_delta": describe(
            [per_seed[s]["languages"][lang]["mean_per_sentence_delta"] for s in seeds_done]),
        "improvement_over_base_control": describe(
            [per_seed[s]["languages"][lang]["improvement_over_base"]["control"] for s in seeds_done]),
        "improvement_over_base_pcgrad": describe(
            [per_seed[s]["languages"][lang]["improvement_over_base"]["pcgrad"] for s in seeds_done]),
    } for lang in LANGS}
    result = {"created_utc": utc_now(), "seeds": seeds_done, "bootstrap_unit": unit,
              "n_boot": args.n_boot, "per_seed": per_seed, "across_seeds": across,
              "sign_convention": "delta = control − pcgrad in bits per byte; positive = PCGrad better",
              "notes": ["Compare BPB only within a language (UTF-8 bytes per character differ "
                        "across scripts).",
                        "Corpus and mean per-sentence deltas are different estimands.",
                        "Three seeds: across-seed statistics are descriptive."]}
    out_final = Path(args.eval_root) / args.output_name
    staging = new_output_dir(out_final)
    try:
        write_json(staging / "comparison.json", result)
        with open(staging / "comparison.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seed", "language", "bpb_base", "bpb_phase5_multi", "bpb_control",
                        "bpb_pcgrad", "corpus_delta", "corpus_ci_low", "corpus_ci_high",
                        "per_sentence_delta", "per_sentence_ci_low", "per_sentence_ci_high",
                        "fraction_pcgrad_better"])
            for s in seeds_done:
                for lang in LANGS:
                    r = per_seed[s]["languages"][lang]
                    w.writerow([s, lang, r["bpb"]["base"], r["bpb"]["phase5_multi"],
                                r["bpb"]["control"], r["bpb"]["pcgrad"],
                                r["corpus_bpb_delta_control_minus_pcgrad"], *r["corpus_delta_ci95"],
                                r["mean_per_sentence_delta"], *r["mean_per_sentence_delta_ci95"],
                                r["fraction_sentences_pcgrad_better"]])
        finalize_output_dir(staging, out_final)
    except BaseException:
        abandon_output_dir(staging)
        raise
    print(json.dumps({l: {k: (v["mean"] if v else None) for k, v in d.items()}
                      for l, d in across.items()}, indent=2))
    print(f"Saved: {out_final}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--method", choices=METHODS, required=True)
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    c.add_argument("--n-boot", type=int, default=2000)
    c.add_argument("--bootstrap-seed", type=int, default=0)
    c.add_argument("--output-name", default="comparison")
    c.add_argument("--allow-unfair", action="store_true")
    for p in (e, c):
        p.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
        p.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    args = ap.parse_args(argv)
    return cmd_evaluate(args) if args.cmd == "evaluate" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
