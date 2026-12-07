#!/usr/bin/env python3
"""BhashaProbe Phase 6B: PCGrad vs ordinary multilingual LoRA fine-tuning.

Both methods run through this script and differ ONLY in step 5 below.

Per optimizer update u (examples taken from an exact replay of the Phase 5
multilingual sampler for the same seed, grouped by language):
  1-3. EN, HI and BN batches of update u.
  4-5. For each language, at the same parameters: clear grads, Phase 5
       token-weighted loss (sum_i n_i * loss_i).backward(), divide by N_l,
       flatten (fixed parameter order, float32).  LoRA weights are hashed
       before and after the three passes.
  6.   method=pcgrad : pcgrad_project() from scripts/phase6/pcgrad.py
       method=control: no projection (what PCGrad *would* do is logged)
  7.   aggregate sum_l (N_l / N) * g_l  (control == Phase 5 gradient)
  8.   write into .grad
  9.   clip_grad_norm_(1.0)  (Phase 5)
  10.  exactly one optimizer.step() + scheduler.step()

Usage
  python -B scripts/phase6/train_pcgrad.py --method pcgrad --seed 42 --dry-run
  python -B scripts/phase6/train_pcgrad.py --method pcgrad --seed 42 --smoke-updates 2
  python -B scripts/phase6/train_pcgrad.py --method pcgrad --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (HERE, ROOT / "scripts" / "phase4_repaired"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pcgrad import pcgrad_project  # noqa: E402  (user's implementation, unmodified)
from p4r_common import (Stream, _is_protected, device_and_dtype,  # noqa: E402
                        environment_info, finalize_output_dir,
                        git_info, new_output_dir, read_jsonl, seed_all, sha256_file,
                        tokenize_texts, utc_now, write_json)

LANGS = ("en", "hi", "bn")
PAIRS = (("en", "hi"), ("en", "bn"), ("hi", "bn"))
DEFAULT_CONFIG = ROOT / "configs" / "phase6" / "pcgrad.yaml"


class ReplayMismatch(RuntimeError):
    pass


class StateChangedError(RuntimeError):
    pass


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
def load_config(path=DEFAULT_CONFIG):
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    required = {"model": ["id", "revision"], "lora": ["r", "alpha", "dropout", "target_modules"],
                "optimizer": ["learning_rate", "weight_decay", "clip_grad_norm"],
                "schedule": ["warmup_ratio"],
                "training": ["token_budget", "tokens_per_update", "max_length", "languages",
                             "stream_seed_stride", "train_truncation"],
                "validation": ["every_tokens", "limit_examples", "at_start"]}
    for section, keys in required.items():
        for k in keys:
            if k not in cfg.get(section, {}):
                raise KeyError(f"Config missing {section}.{k}")
    if tuple(cfg["training"]["languages"]) != LANGS:
        raise ValueError(f"languages must be {LANGS}")
    return cfg


def schedule_lengths(cfg):
    total = max(1, math.ceil(cfg["training"]["token_budget"] / cfg["training"]["tokens_per_update"]))
    warm = max(1, int(total * cfg["schedule"]["warmup_ratio"]))
    return total, warm


def phase5_lr_lambda(total_updates, warmup_updates):
    def lr_lambda(step):
        if step < warmup_updates:
            return (step + 1) / warmup_updates
        return max(0.0, (total_updates - step) / (total_updates - warmup_updates))
    return lr_lambda


# ----------------------------------------------------------------------------
# Exact replay of the Phase 5 multilingual sampler (no model needed)
# ----------------------------------------------------------------------------
def replay_phase5_multi(train_examples, seed, token_budget, tokens_per_update,
                        eval_every, stride=1009, langs=LANGS):
    """Reproduce scripts/phase5/train_lora.py:201-229 for condition=multi.

    Returns {"updates": [[(lang, example), ...], ...], "consumed", "total",
             "eval_marks": [{"after_updates", "tokens", "tokens_by_language"}]}.
    eval_marks give the number of COMPLETED updates when Phase 5 evaluated;
    parameters only change at update boundaries, so evaluating after that
    many updates reproduces Phase 5's evaluated model state.
    """
    quotas = {l: token_budget / len(langs) for l in langs}
    streams = {l: Stream(train_examples[l], seed + i * stride) for i, l in enumerate(langs)}
    consumed = {l: 0 for l in langs}
    updates, current, acc, total = [], [], 0, 0
    next_eval, eval_marks = eval_every, []
    while total < token_budget:
        active = [l for l in langs if consumed[l] < quotas[l]]
        if not active:
            break
        lang = min(active, key=lambda l: consumed[l] / max(quotas[l], 1))
        ex = streams[lang].next()
        n = ex["n_pred"]
        current.append((lang, ex))
        acc += n
        consumed[lang] += n
        total += n
        if acc >= tokens_per_update or total >= token_budget:
            updates.append(current)
            current, acc = [], 0
        if total >= next_eval:
            eval_marks.append({"after_updates": len(updates), "tokens": total,
                               "tokens_by_language": dict(consumed)})
            next_eval += eval_every
    if current:  # Phase 5 flushes a final partial update after the loop
        updates.append(current)
    return {"updates": updates, "consumed": consumed, "total": total, "eval_marks": eval_marks}


def group_update(update):
    batches = {l: [] for l in LANGS}
    for lang, ex in update:
        batches[lang].append(ex)
    return batches


def plan_records(plan):
    """JSON-serialisable description of every update (for hashing/auditing)."""
    recs = []
    for u, upd in enumerate(plan["updates"]):
        b = group_update(upd)
        recs.append({"update": u,
                     "order": [[l, ex["index"]] for l, ex in upd],
                     "tokens": {l: int(sum(e["n_pred"] for e in b[l])) for l in LANGS},
                     "examples": {l: len(b[l]) for l in LANGS},
                     "truncated_examples": {l: int(sum(e.get("status") == "truncated" for e in b[l]))
                                            for l in LANGS}})
    return recs


def plan_sha256(records):
    h = hashlib.sha256()
    for r in records:
        h.update(json.dumps(r, sort_keys=True).encode())
    return h.hexdigest()


def verify_against_phase5(plan, reference_dir, seed):
    """Compare the replay with the Phase 5 multilingual run for this seed."""
    ref = Path(reference_dir) / f"seed_{seed}"
    finals = sorted(ref.glob("final_*_tokens/run_metadata.json"))
    if len(finals) != 1:
        raise ReplayMismatch(f"Expected exactly one Phase 5 final checkpoint in {ref}, got {finals}")
    meta = json.loads(finals[0].read_text())
    report = {"phase5_final": str(finals[0].parent), "checks": []}

    def check(name, ours, theirs):
        ok = ours == theirs
        report["checks"].append({"check": name, "replay": ours, "phase5": theirs, "match": ok})
        return ok

    ok = check("final_total_tokens", plan["total"], meta["tokens_consumed"])
    ok &= check("final_tokens_by_language", plan["consumed"], meta["tokens_by_language"])
    log_path = ref / "training_log.jsonl"
    events = [e for e in read_jsonl(log_path) if e.get("event") == "validation"]
    ours = [(m["tokens"], m["tokens_by_language"]) for m in plan["eval_marks"]]
    theirs = [(e["tokens"], e["tokens_by_language"]) for e in events]
    ok &= check("validation_points", ours, theirs)
    report["all_match"] = bool(ok)
    if not ok:
        raise ReplayMismatch("Replay differs from Phase 5: " +
                             json.dumps([c for c in report["checks"] if not c["match"]])[:2000])
    return report


# ----------------------------------------------------------------------------
# Gradient computation
# ----------------------------------------------------------------------------
def trainable_named(model):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not named or any("lora_" not in n for n, _ in named):
        raise RuntimeError("Trainable parameters must be exactly the LoRA parameters.")
    return named


def lora_hash(named):
    h = hashlib.sha256()
    for name, p in named:
        t = p.detach().to("cpu").contiguous()
        h.update(name.encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def language_gradient(model, named, examples):
    """Phase 5 token-weighted gradient for one language batch.

    Returns (flat float32 CPU tensor, info).  Gradients are cleared before
    and after; parameters receiving no gradient contribute zeros (recorded).
    """
    device = next(model.parameters()).device
    for _, p in named:
        p.grad = None
    tokens, nll = 0, 0.0
    for ex in examples:
        x = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
        if not torch.isfinite(out.loss):
            raise FloatingPointError(f"Non-finite loss for example {ex.get('index')}.")
        n = int(ex["n_pred"])
        (out.loss * n).backward()  # identical to Phase 5
        tokens += n
        nll += float(out.loss.detach().float()) * n
        del out
    missing, pieces = [], []
    for name, p in named:
        if p.grad is None:
            missing.append(name)
            pieces.append(torch.zeros(p.numel(), dtype=torch.float32))
        else:
            pieces.append(p.grad.detach().float().reshape(-1).to("cpu"))
        p.grad = None
    flat = torch.cat(pieces) / max(tokens, 1)
    if not torch.isfinite(flat).all():
        bad = int((~torch.isfinite(flat)).sum())
        raise FloatingPointError(f"{bad} non-finite gradient values.")
    return flat, {"tokens": tokens, "nll_per_token": nll / max(tokens, 1),
                  "examples": len(examples), "missing_params": missing}


def pairwise(vectors):
    """float64 dot/norm/cosine for every language pair present."""
    out = {}
    v64 = {l: v.double() for l, v in vectors.items()}
    for a, b in PAIRS:
        if a in v64 and b in v64:
            dot = float(v64[a] @ v64[b])
            na, nb = float(v64[a].norm()), float(v64[b].norm())
            cos = dot / (na * nb) if na > 0 and nb > 0 else float("nan")
            out[f"{a}_{b}"] = {"dot": dot, "cosine": cos,
                               "negative": (None if math.isnan(cos) else cos < 0)}
    return out


def project(raw, seed, eps):
    """Apply pcgrad.py to the present languages; return projected dict and
    per-task projection statistics."""
    langs = [l for l in LANGS if l in raw]
    if len(langs) < 2:
        return dict(raw), {"projections": 0, "events": []}
    _, projected, diagnostics = pcgrad_project([raw[l] for l in langs], eps=eps, seed=seed)
    out = {l: projected[i] for i, l in enumerate(langs)}
    events = []
    for d in diagnostics:
        i, j = d["task_i"], d["task_j"]
        gj_norm = float(raw[langs[j]].double().norm())
        events.append({"task": langs[i], "against": langs[j], "dot": d["dot_product"],
                       "conflict": d["conflict"],
                       "removed_magnitude": (abs(d["dot_product"]) / gj_norm
                                             if d["conflict"] and gj_norm > 0 else 0.0)})
    per_task = {}
    for l in langs:
        diff = (out[l].double() - raw[l].double()).norm()
        rn = float(raw[l].double().norm())
        per_task[l] = {"projections": sum(e["conflict"] for e in events if e["task"] == l),
                       "removed_norm": float(diff),
                       "removed_fraction_of_norm": float(diff) / rn if rn > 0 else float("nan"),
                       "projected_norm": float(out[l].double().norm())}
    stats = {"projections": sum(e["conflict"] for e in events), "events": events,
             "per_task": per_task}
    if not all(torch.isfinite(v).all() for v in out.values()):
        raise FloatingPointError("Non-finite projected gradient.")
    return out, stats


def aggregate(vectors, tokens):
    total = sum(tokens[l] for l in vectors)
    agg = None
    for l, v in vectors.items():
        term = v * (tokens[l] / total)
        agg = term if agg is None else agg + term
    return agg


def assign_gradient(named, flat):
    offset = 0
    for _, p in named:
        n = p.numel()
        p.grad = flat[offset:offset + n].view(p.shape).to(device=p.device, dtype=p.dtype).clone()
        offset += n
    if offset != flat.numel():
        raise ValueError("Flat gradient size does not match parameters.")


class StepCounter:
    def __init__(self, optimizer):
        self.count = 0
        optimizer.register_step_post_hook(self._hook)

    def _hook(self, *_):
        self.count += 1


def train_update(model, named, optimizer, scheduler, counter, batches, method, update_index,
                 run_seed, clip, eps=1e-12, verify_state=True):
    """One optimizer update (steps 1-10).  Returns a diagnostics record."""
    model.train()
    before = lora_hash(named) if verify_state else None
    raw, info = {}, {}
    for lang in LANGS:
        if not batches[lang]:
            continue
        raw[lang], info[lang] = language_gradient(model, named, batches[lang])
    if not raw:
        raise ValueError(f"Update {update_index} has no examples.")
    if verify_state and lora_hash(named) != before:
        raise StateChangedError(f"Weights changed during gradient computation (update {update_index}).")
    tokens = {l: info[l]["tokens"] for l in raw}
    order_seed = run_seed * 1000003 + update_index
    projected, pstats = project(raw, order_seed, eps)
    used = projected if method == "pcgrad" else raw
    agg = aggregate(used, tokens)
    if not torch.isfinite(agg).all():
        raise FloatingPointError("Non-finite aggregated gradient.")
    assign_gradient(named, agg)
    trainable = [p for _, p in named]
    pre_clip = float(torch.nn.utils.clip_grad_norm_(trainable, clip))
    # float32 on-device (MPS has no float64)
    post_clip = float(torch.stack([p.grad.detach().float().norm() for p in trainable]).norm())
    lr = scheduler.get_last_lr()[0]
    steps_before = counter.count
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    if counter.count != steps_before + 1:
        raise RuntimeError(f"Expected exactly one optimizer step, got {counter.count - steps_before}.")
    return {
        "update": update_index, "method": method, "lr": lr,
        "tokens": tokens, "examples": {l: info[l]["examples"] for l in raw},
        "train_nll_per_token": {l: info[l]["nll_per_token"] for l in raw},
        "languages_present": list(raw),
        "missing_params": {l: info[l]["missing_params"] for l in raw if info[l]["missing_params"]},
        "raw_norm": {l: float(raw[l].double().norm()) for l in raw},
        "raw_pairwise": pairwise(raw),
        "projection_applied": method == "pcgrad",
        "projection_count": pstats["projections"],
        "projection_events": pstats["events"],
        "projection_per_task": pstats.get("per_task"),
        "projected_pairwise": pairwise(projected) if method == "pcgrad" else None,
        "pcgrad_order_seed": order_seed,
        "aggregated_norm_pre_clip": pre_clip, "aggregated_norm_post_clip": post_clip,
        "clipped": pre_clip > clip, "optimizer_steps_total": counter.count,
        "state_verified_unchanged": bool(verify_state),
    }


def eval_loss(model, examples, limit=128):
    """Identical to Phase 5 eval_loss (train_lora.py:70-81)."""
    device = next(model.parameters()).device
    model.eval()
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for ids in [e["ids"] for e in examples[:limit]]:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
            n = len(ids) - 1
            total_nll += float(out.loss.detach().float().cpu()) * n
            total_tokens += n
    model.train()
    return total_nll / max(total_tokens, 1)


# ----------------------------------------------------------------------------
# Full training loop (model-agnostic; used by main() and by tests)
# ----------------------------------------------------------------------------
def run_training(model, plan, val_examples, cfg, method, seed, log_update=None, log_event=None,
                 max_updates=None):
    named = trainable_named(model)
    total_updates, warmup_updates = schedule_lengths(cfg)
    optimizer = torch.optim.AdamW([p for _, p in named], lr=cfg["optimizer"]["learning_rate"],
                                  weight_decay=cfg["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
                                                  phase5_lr_lambda(total_updates, warmup_updates))
    counter = StepCounter(optimizer)
    vcfg = cfg["validation"]
    marks = {}
    for m in plan["eval_marks"]:
        marks.setdefault(m["after_updates"], []).append(m)
    cumulative = {l: 0 for l in LANGS}
    stats = {"conflicts": {f"{a}_{b}": 0 for a, b in PAIRS}, "pairs_measured":
             {f"{a}_{b}": 0 for a, b in PAIRS}, "projections": 0, "updates": 0,
             "clipped_updates": 0}
    start = time.time()

    def evaluate(tag, after_updates, extra=None):
        vals = {l: eval_loss(model, val_examples[l], vcfg["limit_examples"]) for l in LANGS}
        ev = {"event": "validation", "tag": tag, "after_updates": after_updates,
              "tokens_trained": sum(cumulative.values()),
              "tokens_by_language_trained": dict(cumulative), "validation_nll": vals,
              "lr_next": scheduler.get_last_lr()[0], "elapsed_seconds": time.time() - start,
              **(extra or {})}
        if log_event:
            log_event(ev)
        return ev

    if vcfg["at_start"]:
        evaluate("start", 0)
    initial_hash = lora_hash(named)
    n_updates = len(plan["updates"]) if max_updates is None else min(max_updates, len(plan["updates"]))
    for u in range(n_updates):
        batches = group_update(plan["updates"][u])
        rec = train_update(model, named, optimizer, scheduler, counter, batches, method, u, seed,
                           cfg["optimizer"]["clip_grad_norm"],
                           eps=cfg.get("pcgrad", {}).get("eps", 1e-12),
                           verify_state=cfg.get("safety", {}).get("verify_state_every_update", True))
        for l, t in rec["tokens"].items():
            cumulative[l] += t
        rec["cumulative_tokens"] = dict(cumulative)
        rec["elapsed_seconds"] = time.time() - start
        for p, d in rec["raw_pairwise"].items():
            if d["negative"] is not None:
                stats["pairs_measured"][p] += 1
                stats["conflicts"][p] += int(d["negative"])
        stats["projections"] += rec["projection_count"] if method == "pcgrad" else 0
        stats["clipped_updates"] += int(rec["clipped"])
        stats["updates"] += 1
        if log_update:
            log_update(rec)
        for m in marks.get(u + 1, []):
            evaluate("phase5_point", u + 1, {"phase5_tokens": m["tokens"],
                                             "phase5_tokens_by_language": m["tokens_by_language"]})
    if counter.count != n_updates:
        raise RuntimeError(f"Optimizer steps {counter.count} != updates {n_updates}.")
    stats.update({"optimizer_steps": counter.count, "planned_updates": len(plan["updates"]),
                  "schedule_total_updates": total_updates, "warmup_updates": warmup_updates,
                  "tokens_by_language": cumulative, "total_tokens": sum(cumulative.values()),
                  "initial_lora_sha256": initial_hash, "final_lora_sha256": lora_hash(named),
                  "conflict_fraction": {p: (stats["conflicts"][p] / stats["pairs_measured"][p]
                                            if stats["pairs_measured"][p] else None)
                                        for p in stats["conflicts"]},
                  "seconds": time.time() - start})
    return stats


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["control", "pcgrad"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--output-root", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="Tokenize, replay and verify against Phase 5; no model, no outputs.")
    ap.add_argument("--smoke-updates", type=int, default=None,
                    help="Stop after K updates; writes to <output-root>/smoke/ (not a result).")
    ap.add_argument("--skip-phase5-check", action="store_true",
                    help="Do not require the replay to match the Phase 5 logs.")
    ap.add_argument("--allow-download", action="store_true")
    return ap.parse_args(argv)


def load_examples(cfg, tokenizer):
    data_dir = ROOT / cfg["data"]["dir"]
    train, val, stats, hashes = {}, {}, {}, {}
    for lang in LANGS:
        for split, store in (("train", train), ("validation", val)):
            path = data_dir / split / f"{lang}.jsonl"
            rows = read_jsonl(path)
            store[lang], stats[f"{split}_{lang}"] = tokenize_texts(
                [r["text"] for r in rows], tokenizer, cfg["training"]["max_length"],
                cfg["training"]["train_truncation"])
            hashes[str(path.relative_to(ROOT))] = sha256_file(path)
    return train, val, stats, hashes


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    seed = args.seed
    t0 = time.time()
    seed_all(seed)  # same position as Phase 5: before tokenization and model load

    from transformers import AutoModelForCausalLM, AutoTokenizer

    mcfg, tcfg = cfg["model"], cfg["training"]
    tokenizer = AutoTokenizer.from_pretrained(mcfg["id"], revision=mcfg["revision"],
                                              local_files_only=not args.allow_download)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train, val, tok_stats, data_hashes = load_examples(cfg, tokenizer)
    plan = replay_phase5_multi(train, seed, tcfg["token_budget"], tcfg["tokens_per_update"],
                               cfg["validation"]["every_tokens"], tcfg["stream_seed_stride"])
    records = plan_records(plan)
    replay_report = (None if args.skip_phase5_check else
                     verify_against_phase5(plan, ROOT / cfg["data"]["phase5_reference_root"], seed))
    total_updates, warmup_updates = schedule_lengths(cfg)
    per_update_tokens = np.array([[r["tokens"][l] for l in LANGS] for r in records])
    out_root = (args.output_root or ROOT / cfg["experiment"]["output_root"]).resolve()
    run_dir = (out_root / "smoke" if args.smoke_updates else out_root) / args.method / f"seed_{seed}"
    preflight = {
        "method": args.method, "seed": seed, "config": str(args.config),
        "planned_updates": len(records), "schedule_total_updates": total_updates,
        "warmup_updates": warmup_updates, "total_tokens": plan["total"],
        "tokens_by_language": plan["consumed"],
        "updates_missing_a_language": int((per_update_tokens == 0).any(axis=1).sum()),
        "per_update_tokens_per_language": {
            l: {"min": int(per_update_tokens[:, i].min()), "mean": float(per_update_tokens[:, i].mean()),
                "max": int(per_update_tokens[:, i].max())} for i, l in enumerate(LANGS)},
        "truncated_training_examples_used": {
            l: int(sum(r["truncated_examples"][l] for r in records)) for l in LANGS},
        "validation_after_updates": [m["after_updates"] for m in plan["eval_marks"]],
        "update_plan_sha256": plan_sha256(records),
        "phase5_replay_check": replay_report,
        "tokenization": tok_stats, "output_dir": str(run_dir),
        "output_status": "exists (refusing)" if run_dir.exists() else "new",
    }
    print("PREFLIGHT:")
    print(json.dumps(preflight, indent=2, ensure_ascii=False))
    if _is_protected(run_dir):
        raise PermissionError(f"Refusing to write into protected location {run_dir}")
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; refusing to overwrite.")
    if args.dry_run:
        print("Dry run complete: no model loaded, nothing written.")
        return 0

    from peft import LoraConfig, get_peft_model

    device, dtype = device_and_dtype(mcfg.get("dtype", "auto"))
    staging = new_output_dir(run_dir)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            mcfg["id"], revision=mcfg["revision"], dtype=dtype, low_cpu_mem_usage=True,
            local_files_only=not args.allow_download)
        model.to(device)
        model.config.use_cache = False
        if mcfg.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        lcfg = cfg["lora"]
        model = get_peft_model(model, LoraConfig(
            r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"], bias="none",
            task_type="CAUSAL_LM", target_modules=list(lcfg["target_modules"])))
        model.train()

        with open(staging / "update_plan.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        upd_log = open(staging / "update_log.jsonl", "w", encoding="utf-8")
        ev_log = open(staging / "training_log.jsonl", "w", encoding="utf-8")

        def log_update(rec):
            upd_log.write(json.dumps(rec) + "\n"); upd_log.flush()
            pw = {p: round(d["cosine"], 3) for p, d in rec["raw_pairwise"].items()}
            print(f"update {rec['update']}: lr={rec['lr']:.2e} cos={pw} "
                  f"proj={rec['projection_count']} norm={rec['aggregated_norm_pre_clip']:.3f} "
                  f"t={rec['elapsed_seconds']:.0f}s")

        def log_event(ev):
            ev_log.write(json.dumps(ev) + "\n"); ev_log.flush()
            print(ev)

        try:
            stats = run_training(model, plan, val, cfg, args.method, seed, log_update, log_event,
                                 max_updates=args.smoke_updates)
        finally:
            upd_log.close(); ev_log.close()

        tag = f"final_{stats['total_tokens']}_tokens"
        adapter_dir = staging / tag
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        adapter_meta = {
            "condition": f"multi_{args.method}", "method": args.method, "seed": seed,
            "model_id": mcfg["id"], "model_revision": mcfg["revision"], "device": str(device),
            "dtype": str(dtype), "max_length": tcfg["max_length"],
            "token_budget_requested": tcfg["token_budget"], "tokens_consumed": stats["total_tokens"],
            "tokens_by_language": stats["tokens_by_language"],
            "lora": {"r": lcfg["r"], "alpha": lcfg["alpha"], "dropout": lcfg["dropout"],
                     "target_modules": list(lcfg["target_modules"]), "all_layers": True},
            "learning_rate": cfg["optimizer"]["learning_rate"],
            "tokens_per_update": tcfg["tokens_per_update"], "smoke": bool(args.smoke_updates)}
        write_json(adapter_dir / "run_metadata.json", adapter_meta)
        with open(staging / "training_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "complete", "tokens": stats["total_tokens"],
                                "tokens_by_language": stats["tokens_by_language"],
                                "optimizer_steps": stats["optimizer_steps"],
                                "elapsed_seconds": time.time() - t0}) + "\n")
        metadata = {
            "phase": "6B", "created_utc": utc_now(), "argv": sys.argv, "method": args.method,
            "seed": seed, "smoke_updates": args.smoke_updates, "config_file": str(args.config),
            "config_sha256": sha256_file(args.config), "config": cfg,
            "model_revision": mcfg["revision"], "device": str(device), "model_dtype": str(dtype),
            "adapter_param_dtypes": sorted({str(p.dtype) for _, p in trainable_named(model)}),
            "pcgrad_source_sha256": sha256_file(HERE / "pcgrad.py"),
            "aggregation": "token-weighted sum_l (N_l/N) g_l; projection only for method=pcgrad",
            "data_sha256": data_hashes, "tokenization": tok_stats,
            "update_plan_sha256": preflight["update_plan_sha256"],
            "phase5_replay_check": replay_report, "training_stats": stats,
            "adapter_dir": tag, "environment": environment_info(), "git": git_info(),
            "elapsed_seconds": time.time() - t0, "artifacts": {},
        }
        for name in ("update_plan.jsonl", "update_log.jsonl", "training_log.jsonl"):
            metadata["artifacts"][name] = {"sha256": sha256_file(staging / name)}
        metadata["artifacts"][f"{tag}/adapter_model.safetensors"] = {
            "sha256": sha256_file(adapter_dir / "adapter_model.safetensors")}
        write_json(staging / "run_metadata.json", metadata)
        out = finalize_output_dir(staging, run_dir)
    except BaseException:
        print(f"Run failed; partial outputs kept in {staging}", file=sys.stderr)
        raise
    print(json.dumps({"saved": str(out), "optimizer_steps": stats["optimizer_steps"],
                      "tokens_by_language": stats["tokens_by_language"],
                      "conflict_fraction": stats["conflict_fraction"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
