#!/usr/bin/env python3
"""Phase 7 LoRA trainer: the Phase 5 recipe plus schedule matching, token-id
input and complete per-update logging.

The training loop reproduces scripts/phase5/train_lora.py operation for
operation (same seeding position, tokenisation, model loading, LoRA
initialisation, AdamW, LambdaLR, Stream sampler, token-weighted loss,
per-update gradient averaging, clipping), and imports its helper functions.
With ``--update-rule phase5`` and a multilingual condition it is intended to
be bit-identical to train_lora.py (checked on the real model with
scripts/phase7/check_trainer_equivalence.py).

Additions (none changes the arithmetic of training):
* ``--update-rule thresholds --num-updates N``: exactly N optimizer updates,
  update k when the cumulative predicted tokens reach k * budget / N
  (schedule-matched monolingual runs, Experiment A);
* ``--schedule-total-updates`` / ``--warmup-updates``: the LambdaLR horizon
  (default: Phase 5 multilingual, 98 / 2);
* ``--stream-offsets multi``: language L uses stream seed seed + offset(L)
  exactly as in the multilingual run (en 0, hi 1009, bn 2018);
* ``--data-kind token_ids``: pre-tokenized training/validation data (the
  token-shuffled control, Experiment C); text tokens are used as stored;
* per-update log (learning rate used, tokens per language, mean NLL,
  pre-clip gradient norm), separate validation log, initial and final LoRA
  hashes, checkpoint integrity check, full run metadata;
* the run is written to ``<run-dir>.partial`` and renamed on success.  An
  existing run directory is never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (HERE, ROOT / "scripts" / "phase5"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import p7_plan as plan  # noqa: E402

MODEL_ID = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lora_state_hash(model):
    """SHA-256 over all trainable tensors (fixed name order, exact bytes)."""
    import torch
    h = hashlib.sha256()
    for name, p in sorted(((n, p) for n, p in model.named_parameters() if p.requires_grad), key=lambda t: t[0]):
        h.update(name.encode())
        h.update(p.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()


def lora_hash_phase6_format(model):
    """scripts/phase6/train_pcgrad.py:lora_hash (named_parameters order, raw bytes), for cross-checking
    the LoRA initialisation against the Phase 6 runs of the same seed."""
    import torch
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def git_state():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    dirty = run("status", "--porcelain", "--", "scripts", "configs")
    return {"commit": run("rev-parse", "HEAD"), "code_uncommitted": bool(dirty) if dirty is not None else None,
            "uncommitted_files": dirty.splitlines() if dirty else []}


def environment():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "torch", "transformers", "peft", "safetensors", "tokenizers"):
        try:
            info[name] = __import__(name).__version__
        except Exception:
            info[name] = None
    return info


def load_token_id_rows(path, eos, max_length):
    """Token-id data: {"input_ids": [...]} per line -> Phase 5 examples ([EOS] + text ids)."""
    ex, truncated, total = [], 0, 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        text_ids = json.loads(line)["input_ids"]
        if len(text_ids) + 1 > max_length:
            truncated += 1
            text_ids = text_ids[:max_length - 1]
        ids = [eos] + list(text_ids)
        if len(ids) < 2:
            continue
        ex.append(ids)
        total += len(ids) - 1
    return ex, {"examples": len(ex), "truncated_examples": truncated, "predicted_tokens": total}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="Experiment id, e.g. A_schedule_matched")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--condition", required=True,
                    help="Recorded condition label (en, hi, bn, multi, shuffled_multi).")
    ap.add_argument("--languages", required=True, help="Comma-separated training languages, e.g. en or en,hi,bn")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--token-budget", type=int, required=True)
    ap.add_argument("--update-rule", choices=["phase5", "thresholds"], required=True)
    ap.add_argument("--tokens-per-update", type=int, default=plan.PHASE5_TOKENS_PER_UPDATE)
    ap.add_argument("--num-updates", type=int, default=None)
    ap.add_argument("--schedule-total-updates", type=int, default=None,
                    help="LambdaLR horizon; default = Phase 5 multilingual (ceil(200000/2048) = 98)")
    ap.add_argument("--warmup-updates", type=int, default=None, help="default = Phase 5 multilingual (2)")
    ap.add_argument("--stream-offsets", choices=["multi", "phase5_mono"], default="multi")
    ap.add_argument("--data-kind", choices=["text", "token_ids"], default="text")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/phase5")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--eval-every-tokens", type=int, default=50_000)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--expected-updates", type=int, default=None,
                    help="Fail unless the run takes exactly this many optimizer updates.")
    ap.add_argument("--final-validation-limit", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import train_lora as p5  # Phase 5 helper functions, unmodified

    langs = [l.strip() for l in args.languages.split(",") if l.strip()]
    if not all(l in plan.LANGS for l in langs) or len(langs) not in (1, 3):
        raise SystemExit(f"--languages must be one language or en,hi,bn; got {langs}")
    if args.update_rule == "thresholds" and not args.num_updates:
        raise SystemExit("--update-rule thresholds requires --num-updates")
    args.data_dir = args.data_dir.resolve()
    run_dir = args.run_dir.resolve()
    partial = run_dir.with_name(run_dir.name + ".partial")
    if run_dir.exists() or partial.exists():
        raise FileExistsError(f"Refusing to reuse {run_dir} (or {partial}); every run needs a new directory.")
    sched_total, sched_warm = plan.phase5_schedule()
    total_updates = args.schedule_total_updates or sched_total
    warmup_updates = args.warmup_updates or sched_warm
    offsets = (plan.MULTI_STREAM_OFFSETS if args.stream_offsets == "multi"
               else {l: 0 for l in plan.LANGS})
    if len(langs) == 3 and args.stream_offsets != "multi":
        raise SystemExit("multilingual runs must use the Phase 5 multilingual stream offsets")

    # ---- Phase 5 order of operations from here on (train_lora.py:111-176) ----
    p5.seed_all(args.seed)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    device, dtype = p5.device_and_dtype()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data, val_data, token_stats, data_hashes = {}, {}, {}, {}
    for lang in plan.LANGS:  # validation of all three languages is reported; training uses `langs`
        for split, store in (("train", train_data), ("validation", val_data)):
            if split == "train" and lang not in langs:
                continue
            if args.data_kind == "text":
                path = args.data_dir / split / f"{lang}.jsonl"
                store[lang], token_stats[f"{split}_{lang}"] = p5.tokenize_rows(p5.read_rows(path), tokenizer,
                                                                               args.max_length)
            else:
                path = args.data_dir / split / f"{lang}.jsonl"
                store[lang], token_stats[f"{split}_{lang}"] = load_token_id_rows(path, tokenizer.eos_token_id,
                                                                                 args.max_length)
            data_hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = sha256_file(path)

    n_pred = {l: [len(ids) - 1 for ids in train_data[l]] for l in langs}
    predicted = plan.simulate(n_pred, args.seed, langs, args.token_budget, args.update_rule,
                              tokens_per_update=args.tokens_per_update, num_updates=args.num_updates,
                              offsets=offsets, eval_every=args.eval_every_tokens)
    if args.expected_updates is not None and predicted["num_updates"] != args.expected_updates:
        raise SystemExit(f"Plan has {predicted['num_updates']} updates, expected {args.expected_updates}")
    preflight = {"run_id": args.run_id, "condition": args.condition, "languages": langs, "seed": args.seed,
                 "update_rule": args.update_rule, "planned_updates": predicted["num_updates"],
                 "schedule_total_updates": total_updates, "warmup_updates": warmup_updates,
                 "planned_tokens": predicted["total"], "planned_tokens_by_language": predicted["consumed"],
                 "stream_seeds": predicted["stream_seeds"], "token_stats": token_stats, "run_dir": str(run_dir)}
    print("PREFLIGHT:", json.dumps(preflight, indent=2))
    if args.dry_run:
        print("Dry run: no model loaded, nothing written.")
        return 0

    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat()
    model = AutoModelForCausalLM.from_pretrained(args.model_id, revision=args.revision, torch_dtype=dtype,
                                                 low_cpu_mem_usage=True)
    model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                      task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in trainable))
    initial_hash = lora_state_hash(model)
    initial_hash_p6 = lora_hash_phase6_format(model)
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)

    def lr_lambda(step):
        return plan.lr_factor(step, total_updates, warmup_updates)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    streams = {lang: p5.Stream(train_data[lang], args.seed + offsets[lang]) for lang in langs}
    quotas = ({l: args.token_budget / 3 for l in langs} if len(langs) == 3 else {langs[0]: float(args.token_budget)})
    consumed = {lang: 0 for lang in langs}
    optimizer.zero_grad(set_to_none=True)
    accumulated, total_tokens, k, updates = 0, 0, 1, 0
    acc_by_lang, acc_nll, acc_examples = {l: 0 for l in langs}, 0.0, 0
    next_eval = args.eval_every_tokens
    partial.mkdir(parents=True)
    train_log = open(partial / "train_log.jsonl", "w", encoding="utf-8")
    val_log = open(partial / "validation_log.jsonl", "w", encoding="utf-8")

    def do_update(final_flush=False):
        nonlocal accumulated, updates, acc_by_lang, acc_nll, acc_examples
        lr_used = scheduler.get_last_lr()[0]
        for p in trainable:
            if p.grad is not None:
                p.grad.div_(accumulated)
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        rec = {"update": updates, "lr": lr_used, "tokens": accumulated, "tokens_by_language": dict(acc_by_lang),
               "examples": acc_examples, "mean_nll": acc_nll / accumulated,
               "grad_norm_preclip": float(gnorm), "cumulative_tokens": total_tokens,
               "elapsed_seconds": time.time() - t0}
        if final_flush:
            rec["final_flush"] = True
        if not math.isfinite(rec["mean_nll"]) or not math.isfinite(rec["grad_norm_preclip"]):
            raise FloatingPointError(f"non-finite loss or gradient at update {updates}: {rec}")
        train_log.write(json.dumps(rec) + "\n"); train_log.flush()
        updates += 1
        accumulated, acc_by_lang, acc_nll, acc_examples = 0, {l: 0 for l in langs}, 0.0, 0

    try:
        while total_tokens < args.token_budget:
            active = [l for l in langs if consumed[l] < quotas[l]]
            if not active:
                break
            lang = min(active, key=lambda l: consumed[l] / max(quotas[l], 1))
            ids = streams[lang].next()
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
            n = len(ids) - 1
            (out.loss * n).backward()
            acc_nll += float(out.loss.detach().float().cpu()) * n
            accumulated += n
            acc_by_lang[lang] += n
            acc_examples += 1
            consumed[lang] += n
            total_tokens += n
            if args.update_rule == "phase5":
                step = accumulated >= args.tokens_per_update or total_tokens >= args.token_budget
            else:
                step = total_tokens >= k * args.token_budget / args.num_updates or total_tokens >= args.token_budget
            if step:
                do_update()
                k += 1
            if total_tokens >= next_eval:
                vals = {l: p5.eval_loss(model, val_data[l], device) for l in langs}
                ev = {"event": "validation", "tokens": total_tokens, "tokens_by_language": dict(consumed),
                      "validation_nll": vals, "lr": scheduler.get_last_lr()[0], "after_updates": updates,
                      "elapsed_seconds": time.time() - t0}
                val_log.write(json.dumps(ev) + "\n"); val_log.flush()
                print(ev)
                next_eval += args.eval_every_tokens
        if accumulated:
            do_update(final_flush=True)
        train_seconds = time.time() - t0
        final_hash = lora_state_hash(model)
        if args.expected_updates is not None and updates != args.expected_updates:
            raise RuntimeError(f"took {updates} updates, expected {args.expected_updates}")
        if updates != predicted["num_updates"] or consumed != predicted["consumed"]:
            raise RuntimeError(f"run diverged from its plan: {updates} updates / {consumed} vs "
                               f"{predicted['num_updates']} / {predicted['consumed']}")
        adapter_name = f"final_{total_tokens}_tokens"
        meta = {  # Phase 5 run_metadata keys first (read by the evaluator and resolvers)
            "condition": args.condition, "seed": args.seed, "model_id": args.model_id,
            "model_revision": args.revision, "device": str(device), "dtype": str(dtype),
            "max_length": args.max_length, "token_budget_requested": args.token_budget,
            "tokens_consumed": total_tokens, "tokens_by_language": consumed,
            "lora": {"r": args.rank, "alpha": args.alpha, "dropout": args.dropout,
                     "target_modules": ["q_proj", "v_proj"], "all_layers": True},
            "learning_rate": args.learning_rate, "tokens_per_update": args.tokens_per_update,
            "experiment": args.experiment, "run_id": args.run_id, "languages": langs,
            "data_kind": args.data_kind, "data_dir": (str(args.data_dir.relative_to(ROOT)) if args.data_dir.is_relative_to(ROOT) else str(args.data_dir)),
            "data_sha256": data_hashes, "token_stats": token_stats,
            "stream_seeds": predicted["stream_seeds"], "stream_offsets": args.stream_offsets,
            "update_rule": args.update_rule, "num_updates_target": args.num_updates,
            "optimizer_updates": updates, "schedule": {"type": "Phase 5 LambdaLR linear warm-up + linear decay",
                                                       "schedule_total_updates": total_updates,
                                                       "warmup_updates": warmup_updates},
            "optimizer": {"name": "AdamW", "lr": args.learning_rate, "weight_decay": args.weight_decay,
                          "betas": list(optimizer.defaults["betas"]), "eps": optimizer.defaults["eps"],
                          "clip_grad_norm": 1.0},
            "gradient_averaging": "sum over examples of n_i * mean NLL_i, divided by the tokens in the update",
            "trainable_parameters": n_trainable, "initial_lora_sha256": initial_hash, "initial_lora_sha256_phase6_format": initial_hash_p6,
            "final_lora_sha256": final_hash, "train_seconds": train_seconds, "started_utc": started,
            "environment": environment(), "git": git_state()}
        p5.save_adapter(model, tokenizer, partial / adapter_name, meta)
        # checkpoint integrity: reload the saved weights and compare with the live parameters
        from safetensors.torch import load_file
        saved = load_file(str(partial / adapter_name / "adapter_model.safetensors"))
        live = {n.replace(".default", ""): p.detach().to("cpu") for n, p in model.named_parameters() if p.requires_grad}
        live = {n[len("base_model.model."):] if n.startswith("base_model.model.") else n: v for n, v in live.items()}
        saved_n = {k[len("base_model.model."):] if k.startswith("base_model.model.") else k: v for k, v in saved.items()}
        integrity = {"tensors_saved": len(saved), "tensors_live": len(live),
                     "names_match": set(saved_n) == set(live),
                     "values_match": set(saved_n) == set(live) and all(torch.equal(saved_n[n].to(live[n].dtype), live[n]) for n in live),
                     "all_finite": all(bool(torch.isfinite(v).all()) for v in saved.values()),
                     "lora_B_nonzero": all(bool(v.abs().sum() > 0) for n, v in saved.items() if "lora_B" in n),
                     "adapter_model_sha256": sha256_file(partial / adapter_name / "adapter_model.safetensors")}
        integrity["ok"] = all(integrity[k] for k in ("names_match", "values_match", "all_finite", "lora_B_nonzero"))
        if not integrity["ok"]:
            raise RuntimeError(f"checkpoint integrity failed: {integrity}")
        final_vals = {l: p5.eval_loss(model, val_data[l], device, limit=args.final_validation_limit) for l in plan.LANGS}
        ev = {"event": "final_validation", "tokens": total_tokens, "validation_nll": final_vals,
              "limit_examples": args.final_validation_limit, "after_updates": updates,
              "elapsed_seconds": time.time() - t0}
        val_log.write(json.dumps(ev) + "\n")
        train_log.close(); val_log.close()
        manifest = {"run_id": args.run_id, "experiment": args.experiment, "status": "complete",
                    "adapter_dir": adapter_name, "checkpoint_integrity": integrity, "preflight": preflight,
                    "optimizer_updates": updates, "tokens_consumed": total_tokens, "tokens_by_language": consumed,
                    "train_log_sha256": sha256_file(partial / "train_log.jsonl"),
                    "validation_log_sha256": sha256_file(partial / "validation_log.jsonl"),
                    "run_metadata_sha256": sha256_file(partial / adapter_name / "run_metadata.json"),
                    "wall_seconds": time.time() - t0, "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "argv": sys.argv}
        (partial / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        partial.rename(run_dir)
        print("Saved:", run_dir)
        return 0
    finally:
        for f in (train_log, val_log):
            if not f.closed:
                f.close()
        if device.type == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
