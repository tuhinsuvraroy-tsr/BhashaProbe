#!/usr/bin/env python3
"""Predeclare the update counts and schedules of the final Phase 7 programme.

Model-free (tokenizer only).  For every seed in {42, 123, 2026, 7, 3407}:

1. Replays the Phase 5 multilingual sampler (200,000 tokens, 2,048 tokens per
   update) and, for seeds 42/123/2026, checks the replay against the Phase 5
   run logs and run metadata (final tokens, tokens per language, validation
   crossing points) and against the Phase 6 replay manifest (update counts).
2. Sets the schedule-matched monolingual target for that seed: the same number
   of optimizer updates N_s as the multilingual reference, the same Phase 5
   schedule (98 planned updates, 2 warm-up updates), 66,667 predicted tokens,
   update k taken when the cumulative count reaches k * 66,667 / N_s.  Each
   language uses the stream seed it has in the multilingual run (seed + 0 /
   1009 / 2018), so it sees the same sentences, in the same order.
3. Records the learning rate of every update, the per-update token counts and
   the overlap between the monolingual and multilingual example sets.

Output: results/phase7/manifests/schedule_targets.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (HERE, ROOT / "scripts" / "phase5"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p7_plan as plan  # noqa: E402

SEEDS = (42, 123, 2026, 7, 3407)
PHASE5_SEEDS = (42, 123, 2026)
DATA_DIR = ROOT / "data/processed/phase5"
MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
PEAK_LR = 2e-4


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def n_pred_from_text(tokenizer, lang, max_length=512):
    import train_lora as p5
    rows = p5.read_rows(DATA_DIR / "train" / f"{lang}.jsonl")
    ex, stats = p5.tokenize_rows(rows, tokenizer, max_length)
    return [len(ids) - 1 for ids in ex], stats


def verify_phase5(sim, seed):
    ref = ROOT / "results/phase5/multi" / f"seed_{seed}"
    finals = sorted(ref.glob("final_*_tokens/run_metadata.json"))
    if len(finals) != 1:
        raise SystemExit(f"expected one Phase 5 final adapter in {ref}")
    meta = json.loads(finals[0].read_text())
    events = [json.loads(l) for l in open(ref / "training_log.jsonl") if l.strip()]
    vals = [(e["tokens"], e["tokens_by_language"]) for e in events if e.get("event") == "validation"]
    checks = {
        "final_tokens": (sim["total"], meta["tokens_consumed"]),
        "tokens_by_language": (sim["consumed"], meta["tokens_by_language"]),
        "validation_points": ([(m["tokens"], m["tokens_by_language"]) for m in sim["eval_marks"]],
                              [list(v) for v in vals]),
    }
    out = {}
    for k, (ours, theirs) in checks.items():
        if k == "validation_points":
            ours = [list(v) for v in ours]
        out[k] = {"replay": ours, "phase5": theirs, "match": ours == theirs}
    p6 = json.loads((ROOT / "reports/phase6/PHASE6_RUN_MANIFEST.json").read_text())
    p6_updates = {r["seed"]: r["optimizer_updates"] for r in p6["runs"] if r["method"] == "control"}
    out["phase6_replay_update_count"] = {"replay": sim["num_updates"], "phase6": p6_updates.get(seed),
                                         "match": sim["num_updates"] == p6_updates.get(seed)}
    out["phase5_adapter"] = str(finals[0].parent.relative_to(ROOT))
    out["all_match"] = all(v["match"] for v in out.values() if isinstance(v, dict) and "match" in v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase7/manifests/schedule_targets.json")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    n_pred, tok_stats = {}, {}
    for lang in plan.LANGS:
        n_pred[lang], tok_stats[lang] = n_pred_from_text(tok, lang)
    total_sched, warm = plan.phase5_schedule()
    result = {"schedule": {"type": "Phase 5 LambdaLR: linear warm-up then linear decay",
                           "schedule_total_updates": total_sched, "warmup_updates": warm,
                           "peak_learning_rate": PEAK_LR},
              "data": {f"train/{l}.jsonl": sha256_file(DATA_DIR / "train" / f"{l}.jsonl") for l in plan.LANGS},
              "tokenization": tok_stats, "seeds": {}}
    for seed in SEEDS:
        multi = plan.simulate(n_pred, seed, plan.LANGS, plan.PHASE5_REFERENCE_BUDGET, "phase5",
                              tokens_per_update=plan.PHASE5_TOKENS_PER_UPDATE)
        n_s = multi["num_updates"]
        entry = {"multilingual_reference": {
            "num_updates": n_s, "total_tokens": multi["total"], "tokens_by_language": multi["consumed"],
            "stream_seeds": multi["stream_seeds"],
            "tokens_per_update": {"min": min(u["tokens"] for u in multi["updates"]),
                                  "max": max(u["tokens"] for u in multi["updates"]),
                                  "mean": multi["total"] / n_s},
            "learning_rate_per_update": plan.lr_trajectory(n_s, total_sched, warm, PEAK_LR)},
            "monolingual_matched": {}}
        if seed in PHASE5_SEEDS:
            entry["multilingual_reference"]["phase5_verification"] = verify_phase5(multi, seed)
            if not entry["multilingual_reference"]["phase5_verification"]["all_match"]:
                raise SystemExit(f"seed {seed}: replay does not match Phase 5: "
                                 + json.dumps(entry["multilingual_reference"]["phase5_verification"])[:1500])
        for lang in plan.LANGS:
            mono = plan.simulate(n_pred, seed, [lang], plan.MONO_MATCHED_BUDGET, "thresholds", num_updates=n_s)
            if mono["num_updates"] != n_s:
                raise SystemExit(f"{lang} seed {seed}: {mono['num_updates']} updates, target {n_s}")
            multi_set = set(multi["used_indices"][lang])
            mono_set = set(mono["used_indices"][lang])
            toks = [u["tokens"] for u in mono["updates"]]
            entry["monolingual_matched"][lang] = {
                "num_updates": mono["num_updates"], "total_tokens": mono["total"],
                "stream_seed": mono["stream_seeds"][lang],
                "tokens_per_update": {"min": min(toks), "max": max(toks), "mean": mono["total"] / n_s},
                "examples": len(mono["used_indices"][lang]),
                "examples_shared_with_multilingual": len(mono_set & multi_set),
                "multilingual_examples_of_this_language": len(multi_set),
                "multilingual_tokens_of_this_language": multi["consumed"][lang]}
        result["seeds"][str(seed)] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for seed, e in result["seeds"].items():
        m = e["multilingual_reference"]
        print(seed, "N =", m["num_updates"], "multi tokens", m["total_tokens"], m["tokens_by_language"],
              "| phase5 check:", m.get("phase5_verification", {}).get("all_match", "n/a"),
              "| mono:", {l: (v["total_tokens"], v["tokens_per_update"]["min"], v["tokens_per_update"]["max"],
                              f"{v['examples_shared_with_multilingual']}/{v['examples']}")
                          for l, v in e["monolingual_matched"].items()})
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
