#!/usr/bin/env python3
"""Evaluate base model or a Phase-5 adapter on FLORES devtest; report NLL and bits/byte."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"

def read_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def device_dtype():
    if torch.cuda.is_available():
        return torch.device("cuda"), (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    if torch.backends.mps.is_available(): return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32

def score(model, tokenizer, text, device, max_length):
    text_ids = tokenizer.encode(text, add_special_tokens=False)
    # Match the training objective: EOS is a left boundary/context marker;
    # every actual text token is scored, and no terminal EOS is scored.
    ids = [tokenizer.eos_token_id] + text_ids[:max_length-1]
    if len(ids) < 2: return None
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
    n = len(ids)-1
    nll = float(out.loss.detach().float().cpu())*n
    nbytes = len(text.encode("utf-8"))
    return {"nll_nats":nll, "predicted_tokens":n, "utf8_bytes":nbytes,
            "bpb":nll/(math.log(2)*max(nbytes,1))}

def bootstrap_ci(values, seed=42, reps=5000):
    a = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for i in range(reps):
        means[i] = rng.choice(a, size=len(a), replace=True).mean()
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, help="Use 'base' for the unadapted model.")
    ap.add_argument("--run-label", default=None,
                    help="Unique output label, e.g. en_seed42_Bover3 or en_seed42_B.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--base-results-dir", type=Path, default=None)
    ap.add_argument("--eval-dir", type=Path, default=ROOT/"data/processed/phase5/eval/flores_devtest")
    ap.add_argument("--output-dir", type=Path, default=ROOT/"results/phase5/evaluation")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="0 means use the full devtest set.")
    args = ap.parse_args()

    device, dtype = device_dtype()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.revision, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"condition":args.condition,"seed":args.seed,"model_id":args.model_id,
               "revision":args.revision,"device":str(device),"dtype":str(dtype),
               "languages":{}}
    for lang in ("en","hi","bn"):
        rows = read_rows(args.eval_dir/f"{lang}.jsonl")
        if args.limit: rows = rows[:args.limit]
        scored = []
        for row in rows:
            item = score(model, tokenizer, row["text"], device, args.max_length)
            if item is not None: scored.append(item)
        total_nll = sum(x["nll_nats"] for x in scored)
        total_tokens = sum(x["predicted_tokens"] for x in scored)
        total_bytes = sum(x["utf8_bytes"] for x in scored)
        bpb = total_nll/(math.log(2)*max(total_bytes,1))
        result = {"n":len(scored),"total_nll_nats":total_nll,"predicted_tokens":total_tokens,
                  "utf8_bytes":total_bytes,"mean_nll_per_token":total_nll/max(total_tokens,1),
                  "perplexity":math.exp(min(total_nll/max(total_tokens,1),20)),
                  "bits_per_byte":bpb}
        summary["languages"][lang] = result
        suffix = args.run_label or ("base" if args.condition == "base" else f"{args.condition}_seed{args.seed}")
        per_path = args.output_dir/f"{suffix}_{lang}_per_example.jsonl"
        with open(per_path,"w",encoding="utf-8") as f:
            for row, s in zip(rows, scored):
                f.write(json.dumps({"text":row["text"],**s},ensure_ascii=False)+"\n")

        if args.condition != "base" and args.base_results_dir:
            base_path = args.base_results_dir/f"base_{lang}_per_example.jsonl"
            base = read_rows(base_path)
            if len(base) != len(scored):
                raise ValueError(f"Base/adapted evaluation row mismatch for {lang}.")
            deltas = [b["bpb"]-s["bpb"] for b,s in zip(base,scored)]
            result["bpb_improvement_vs_base"] = float(np.mean(deltas))
            result["paired_bootstrap_95ci"] = bootstrap_ci(deltas, seed=args.seed)
            result["positive_fraction"] = float(np.mean(np.asarray(deltas)>0))

    summary_label = args.run_label or ("base" if args.condition=="base" else f"{args.condition}_seed{args.seed}")
    out_path = args.output_dir/f"{summary_label}_summary.json"
    out_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("Saved:",out_path)

if __name__ == "__main__":
    main()
