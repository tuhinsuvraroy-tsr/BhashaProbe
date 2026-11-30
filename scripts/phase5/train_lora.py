#!/usr/bin/env python3
"""Token-budget-controlled LoRA causal-LM fine-tuning for BhashaProbe Phase 5."""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"

def read_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try: torch.mps.manual_seed(seed)
        except Exception: pass

def device_and_dtype():
    if torch.cuda.is_available():
        return torch.device("cuda"), (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32

def tokenize_rows(rows, tokenizer, max_length):
    result, truncated, total = [], 0, 0
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Tokenizer has no EOS token; do not silently invent one.")
    for row in rows:
        text_ids = tokenizer.encode(row["text"], add_special_tokens=False)
        # Qwen has no BOS token in this setup. Use EOS as a sentence-boundary
        # context marker, prepend it, and let the causal shift predict every
        # actual text token. The marker itself is not a prediction target.
        if len(text_ids) + 1 > max_length:
            truncated += 1
            text_ids = text_ids[:max_length-1]
        ids = [eos] + text_ids
        if len(ids) < 2:
            continue
        result.append(ids)
        total += len(ids)-1
    return result, {"examples": len(result), "truncated_examples": truncated,
                    "predicted_tokens": total}

class Stream:
    def __init__(self, examples, seed):
        if not examples: raise ValueError("Empty tokenized training split.")
        self.examples = examples
        self.rng = random.Random(seed)
        self.order = list(range(len(examples)))
        self.rng.shuffle(self.order)
        self.pos = 0
    def next(self):
        if self.pos >= len(self.order):
            self.rng.shuffle(self.order); self.pos = 0
        item = self.examples[self.order[self.pos]]
        self.pos += 1
        return item

def eval_loss(model, examples, device, limit=128):
    model.eval()
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for ids in examples[:limit]:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
            n = len(ids)-1
            total_nll += float(out.loss.detach().float().cpu()) * n
            total_tokens += n
    model.train()
    return total_nll/max(total_tokens, 1)

def save_adapter(model, tokenizer, out_dir, metadata):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir/"run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["en","hi","bn","multi"], required=True)
    ap.add_argument("--token-budget", type=int, required=True,
                    help="Total predicted-token budget across all languages.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--tokens-per-update", type=int, default=2048)
    ap.add_argument("--eval-every-tokens", type=int, default=50000)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--data-dir", type=Path, default=ROOT/"data/processed/phase5")
    ap.add_argument("--output-dir", type=Path, default=ROOT/"results/phase5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    seed_all(args.seed)
    langs = ["en","hi","bn"] if args.condition == "multi" else [args.condition]
    device, dtype = device_and_dtype()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data, val_data, token_stats = {}, {}, {}
    for lang in langs:
        tr = read_rows(args.data_dir/"train"/f"{lang}.jsonl")
        va = read_rows(args.data_dir/"validation"/f"{lang}.jsonl")
        train_data[lang], token_stats[f"train_{lang}"] = tokenize_rows(tr, tokenizer, args.max_length)
        val_data[lang], token_stats[f"validation_{lang}"] = tokenize_rows(va, tokenizer, args.max_length)
    print("TOKEN PREFLIGHT:", json.dumps(token_stats, indent=2))
    if args.dry_run:
        print("Dry run complete; no model loaded and no training performed.")
        return

    if args.token_budget <= 0:
        raise ValueError("--token-budget must be positive.")
    quotas = ({lang: args.token_budget/3 for lang in langs}
              if args.condition == "multi" else {langs[0]: float(args.token_budget)})
    for lang in langs:
        available = token_stats[f"train_{lang}"]["predicted_tokens"]
        if available < quotas[lang]:
            raise ValueError(
                f"{lang}: requested exposure quota is {quotas[lang]:.0f} tokens, "
                f"but only {available} unique training tokens are available after "
                "deduplication/truncation. Reduce --token-budget; this first experiment "
                "must not silently recycle examples."
            )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.revision, torch_dtype=dtype,
        low_cpu_mem_usage=True
    )
    model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj","v_proj"]
    )
    model = get_peft_model(model, lora)
    model.train()
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    total_updates = max(1, math.ceil(args.token_budget/args.tokens_per_update))
    warmup_updates = max(1, int(total_updates*args.warmup_ratio))
    def lr_lambda(step):
        if step < warmup_updates: return (step+1)/warmup_updates
        return max(0.0, (total_updates-step)/(total_updates-warmup_updates))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    streams = {lang: Stream(train_data[lang], args.seed + i*1009)
               for i, lang in enumerate(langs)}
    consumed = {lang: 0 for lang in langs}
    optimizer.zero_grad(set_to_none=True)
    accumulated_tokens = 0
    total_tokens = 0
    next_eval = args.eval_every_tokens
    checkpoint_saved = False
    start = time.time()
    run_dir = args.output_dir/args.condition/f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir/"training_log.jsonl"
    log = open(log_path, "a", encoding="utf-8")

    def log_event(event):
        log.write(json.dumps(event, ensure_ascii=False)+"\n"); log.flush()

    def save(tag):
        meta = {
            "condition": args.condition, "seed": args.seed, "model_id": args.model_id,
            "model_revision": args.revision, "device": str(device), "dtype": str(dtype),
            "max_length": args.max_length, "token_budget_requested": args.token_budget,
            "tokens_consumed": total_tokens, "tokens_by_language": consumed,
            "lora": {"r":args.rank,"alpha":args.alpha,"dropout":args.dropout,
                     "target_modules":["q_proj","v_proj"],"all_layers":True},
            "learning_rate":args.learning_rate, "tokens_per_update":args.tokens_per_update
        }
        save_adapter(model, tokenizer, run_dir/tag, meta)
        print("Saved:", run_dir/tag)

    try:
        while total_tokens < args.token_budget:
            active = [l for l in langs if consumed[l] < quotas[l]]
            if not active: break
            # Choose the language with the lowest fraction of its exposure quota.
            lang = min(active, key=lambda l: consumed[l]/max(quotas[l],1))
            ids = streams[lang].next()
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
            n = len(ids)-1
            (out.loss*n).backward()
            accumulated_tokens += n
            consumed[lang] += n
            total_tokens += n

            if accumulated_tokens >= args.tokens_per_update or total_tokens >= args.token_budget:
                for p in trainable:
                    if p.grad is not None: p.grad.div_(accumulated_tokens)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                accumulated_tokens = 0

            if total_tokens >= next_eval:
                vals = {l: eval_loss(model, val_data[l], device) for l in langs}
                event = {"event":"validation","tokens":total_tokens,
                         "tokens_by_language":consumed,"validation_nll":vals,
                         "lr":scheduler.get_last_lr()[0],"elapsed_seconds":time.time()-start}
                log_event(event); print(event)
                next_eval += args.eval_every_tokens

            if args.condition != "multi" and not checkpoint_saved and total_tokens >= args.token_budget/3:
                # Flush pending token-accumulated gradients so this checkpoint
                # represents an actual optimizer update at the B/3 exposure point.
                if accumulated_tokens:
                    for p in trainable:
                        if p.grad is not None: p.grad.div_(accumulated_tokens)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                    accumulated_tokens = 0
                save(f"checkpoint_{total_tokens}_tokens")
                checkpoint_saved = True

        if accumulated_tokens:
            for p in trainable:
                if p.grad is not None: p.grad.div_(accumulated_tokens)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)

        save(f"final_{total_tokens}_tokens")
        log_event({"event":"complete","tokens":total_tokens,"tokens_by_language":consumed,
                   "elapsed_seconds":time.time()-start})
    finally:
        log.close()
        if device.type == "mps":
            try: torch.mps.empty_cache()
            except Exception: pass

if __name__ == "__main__":
    main()
