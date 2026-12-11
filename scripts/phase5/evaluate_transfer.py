#!/usr/bin/env python3
"""Evaluate base model or a Phase-5 adapter on FLORES devtest; report NLL and bits/byte.

Scoring is unchanged from the version that produced the Phase 5 results
(``score()`` is byte-identical; see tests/phase5/test_evaluate_transfer.py).
Provenance and safety were added on 2026-12-07:

* every summary records the adapter path, adapter SHA-256, adapter config,
  the adapter's training metadata, the model revision, the evaluation
  configuration and the evaluation-data hashes;
* the adapter's ``run_metadata.json`` must agree with ``--condition``,
  ``--seed`` and ``--revision``;
* existing output files are never overwritten (the run refuses before loading
  the model); outputs are written under temporary names and renamed only
  after every check passes;
* each scored example carries its position and source id; nothing is paired
  with ``zip``.  Unscorable sentences raise instead of being skipped;
* the base comparison is aligned by position and text and fails on any
  missing, extra, duplicated or reordered example;
* the number of scored examples is checked before the summary is saved.

Estimands: ``bits_per_byte`` is corpus-level BPB (sum NLL / (ln 2 * sum bytes)).
``corpus_bpb_improvement_vs_base`` is base minus adapter corpus BPB.
``bpb_improvement_vs_base`` is kept for backward compatibility and is the MEAN
PER-SENTENCE improvement (a different estimand).
"""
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
LANGS = ("en", "hi", "bn")
SCORE_SOURCE_SHA256 = "b741c5e95e8165e07101c9883d75223259b772df3dd7f4b1b12725940237bae9"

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

def score_extended(model, tokenizer, text, device, max_length):
    """score() plus diagnostics, from the SAME forward call as score().

    ``nll_nats`` is computed exactly as in score() (out.loss * n of an identical
    call), so corpus BPB is unchanged.  Added per example: the NLL of the first
    predicted text token (the token predicted from the [EOS] marker alone), the
    UTF-8 bytes covered by that token (from the tokenizer offset mapping), the
    untruncated text-token count and a truncation flag.
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    text_ids = list(enc["input_ids"])
    if text_ids != tokenizer.encode(text, add_special_tokens=False):
        raise RuntimeError("offset-mapping tokenization differs from encode(); refusing to score")
    ids = [tokenizer.eos_token_id] + text_ids[:max_length-1]
    if len(ids) < 2: return None
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
        first = float(-torch.log_softmax(out.logits[0, 0].float(), dim=-1)[ids[1]].cpu())
    n = len(ids)-1
    nll = float(out.loss.detach().float().cpu())*n
    nbytes = len(text.encode("utf-8"))
    first_end = enc["offset_mapping"][0][1]
    return {"nll_nats":nll, "predicted_tokens":n, "utf8_bytes":nbytes,
            "bpb":nll/(math.log(2)*max(nbytes,1)),
            "first_token_nll_nats": first, "first_token_utf8_bytes": len(text[:first_end].encode("utf-8")),
            "text_tokens": len(text_ids), "truncated": len(text_ids) > max_length-1}


def extended_summary(scored):
    """Diagnostics aggregated over a language (only for score_extended records)."""
    nll = sum(x["nll_nats"] for x in scored)
    first = sum(x["first_token_nll_nats"] for x in scored)
    nbytes = sum(x["utf8_bytes"] for x in scored)
    fbytes = sum(x["first_token_utf8_bytes"] for x in scored)
    toks = sum(x["predicted_tokens"] for x in scored)
    return {"first_token_nll_total": first, "first_token_utf8_bytes_total": fbytes,
            "bits_per_byte_excluding_first_token": (nll - first) / (math.log(2) * max(nbytes - fbytes, 1)),
            "mean_nll_per_token_excluding_first": (nll - first) / max(toks - len(scored), 1),
            "mean_first_token_nll": first / max(len(scored), 1),
            "truncated_examples": int(sum(bool(x["truncated"]) for x in scored))}


def bootstrap_ci(values, seed=42, reps=5000):
    a = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(reps)
    for i in range(reps):
        means[i] = rng.choice(a, size=len(a), replace=True).mean()
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


# ---------------------------------------------------------------------------
# Provenance, alignment and output safety (model-free; unit tested)
# ---------------------------------------------------------------------------
class EvaluationIntegrityError(RuntimeError):
    """Raised when an evaluation would be misaligned, incomplete or unsafe."""


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def example_id(row, position):
    """Stable id for an evaluation row: its source id when present, else its position."""
    sid = row.get("source_id", row.get("id"))
    return str(sid) if sid is not None else f"pos{position}"


def check_example_ids(rows, lang):
    ids = [example_id(r, i) for i, r in enumerate(rows)]
    dup = sorted({i for i in ids if ids.count(i) > 1}) if len(set(ids)) != len(ids) else []
    if dup:
        raise EvaluationIntegrityError(f"{lang}: duplicate example ids {dup[:5]}")
    return ids


def adapter_provenance(adapter_dir, condition, seed, revision):
    """Hashes and training metadata of an adapter; fails on any inconsistency."""
    adapter_dir = Path(adapter_dir)
    weights = adapter_dir / "adapter_model.safetensors"
    config = adapter_dir / "adapter_config.json"
    for p in (weights, config):
        if not p.is_file():
            raise EvaluationIntegrityError(f"Adapter file missing: {p}")
    cfg = json.loads(config.read_text(encoding="utf-8"))
    prov = {"adapter_dir": str(adapter_dir.resolve()),
            "adapter_dir_relative": _relative(adapter_dir),
            "adapter_model_sha256": sha256_file(weights),
            "adapter_config_sha256": sha256_file(config),
            "adapter_config": {k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout",
                                                       "target_modules", "base_model_name_or_path",
                                                       "layers_to_transform", "bias")},
            "training_metadata": None}
    meta_path = adapter_dir / "run_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        keep = ("condition", "seed", "model_revision", "tokens_consumed", "token_budget_requested",
                "tokens_by_language", "learning_rate", "max_length", "tokens_per_update")
        prov["training_metadata"] = {k: meta.get(k) for k in keep if k in meta}
        prov["run_metadata_sha256"] = sha256_file(meta_path)
        problems = []
        if "condition" in meta and meta["condition"] != condition:
            problems.append(f"condition {meta['condition']!r} != --condition {condition!r}")
        if "seed" in meta and int(meta["seed"]) != int(seed):
            problems.append(f"seed {meta['seed']} != --seed {seed}")
        if meta.get("model_revision") not in (None, revision):
            problems.append(f"model_revision {meta['model_revision']} != --revision {revision}")
        if problems:
            raise EvaluationIntegrityError("Adapter metadata mismatch: " + "; ".join(problems))
    return prov


def _relative(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def planned_outputs(output_dir, label):
    output_dir = Path(output_dir)
    files = [output_dir / f"{label}_{lang}_per_example.jsonl" for lang in LANGS]
    return files + [output_dir / f"{label}_summary.json"]


def refuse_existing(paths):
    existing = [str(p) for p in paths if Path(p).exists() or Path(str(p) + ".partial").exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing evaluation output(s): "
                              + ", ".join(existing) + ". Choose a new --output-dir or --run-label.")


def score_rows(rows, scorer, lang, expected_n=None):
    """Score every row in order; returns records carrying position and example id."""
    ids = check_example_ids(rows, lang)
    out = []
    for i, (row, eid) in enumerate(zip_strict(rows, ids)):
        s = scorer(row["text"])
        if s is None:
            raise EvaluationIntegrityError(f"{lang}: example {eid} (position {i}) is unscorable; "
                                           "refusing to skip it silently.")
        rec = {"position": i, "example_id": eid, "text": row["text"], **s}
        if not math.isfinite(rec["nll_nats"]):
            raise EvaluationIntegrityError(f"{lang}: non-finite NLL for example {eid}.")
        out.append(rec)
    if expected_n is not None and len(out) != expected_n:
        raise EvaluationIntegrityError(f"{lang}: scored {len(out)} examples, expected {expected_n}.")
    return out


def zip_strict(a, b):
    if len(a) != len(b):
        raise EvaluationIntegrityError(f"Length mismatch: {len(a)} vs {len(b)}")
    return zip(a, b)


def align_with_base(scored, base_rows, lang):
    """Pair adapter and base records by position AND text; any mismatch is fatal."""
    if len(base_rows) != len(scored):
        raise EvaluationIntegrityError(f"{lang}: base has {len(base_rows)} examples, "
                                       f"adapter has {len(scored)}.")
    pairs = []
    for i, (s, b) in enumerate(zip_strict(scored, base_rows)):
        if s["position"] != i or b.get("text") != s["text"]:
            raise EvaluationIntegrityError(f"{lang}: base/adapter example mismatch at position {i}.")
        if "example_id" in b and b["example_id"] != s["example_id"]:
            raise EvaluationIntegrityError(f"{lang}: example id mismatch at position {i}.")
        pairs.append((b, s))
    return pairs


def corpus_summary(scored):
    total_nll = sum(x["nll_nats"] for x in scored)
    total_tokens = sum(x["predicted_tokens"] for x in scored)
    total_bytes = sum(x["utf8_bytes"] for x in scored)
    return {"n": len(scored), "total_nll_nats": total_nll, "predicted_tokens": total_tokens,
            "utf8_bytes": total_bytes, "mean_nll_per_token": total_nll / max(total_tokens, 1),
            "perplexity": math.exp(min(total_nll / max(total_tokens, 1), 20)),
            "bits_per_byte": total_nll / (math.log(2) * max(total_bytes, 1))}


def base_comparison(pairs, seed):
    deltas = [b["bpb"] - s["bpb"] for b, s in pairs]
    base_bpb = sum(b["nll_nats"] for b, _ in pairs) / (math.log(2) * sum(b["utf8_bytes"] for b, _ in pairs))
    ad_bpb = sum(s["nll_nats"] for _, s in pairs) / (math.log(2) * sum(s["utf8_bytes"] for _, s in pairs))
    return {"corpus_bpb_improvement_vs_base": base_bpb - ad_bpb,
            "base_bits_per_byte": base_bpb,
            "bpb_improvement_vs_base": float(np.mean(deltas)),
            "bpb_improvement_vs_base_estimand": "mean per-sentence BPB difference (base - adapter)",
            "paired_bootstrap_95ci": bootstrap_ci(deltas, seed=seed),
            "paired_bootstrap_unit": "sentence (ignores FLORES document clustering)",
            "positive_fraction": float(np.mean(np.asarray(deltas) > 0))}


def write_outputs_atomically(contents):
    """contents: {final_path: text}.  Writes *.partial files, then renames all."""
    refuse_existing(contents)
    partials = []
    try:
        for path, text in contents.items():
            tmp = Path(str(path) + ".partial")
            tmp.write_text(text, encoding="utf-8")
            partials.append((tmp, Path(path)))
        for tmp, final in partials:
            tmp.rename(final)
    except BaseException:
        for tmp, _ in partials:
            if tmp.exists():
                tmp.unlink()
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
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
    ap.add_argument("--expected-n", type=int, default=1012,
                    help="Required number of scored examples per language (ignored with --limit).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Check inputs, provenance and output paths; load no model, write nothing.")
    ap.add_argument("--extended", action="store_true",
                    help="Use score_extended (first-token diagnostic, truncation flags), verify that every "
                         "saved LoRA tensor was loaded, and check tokenizer consistency.  Primary NLL unchanged.")
    args = ap.parse_args(argv)

    if args.condition != "base" and args.adapter_dir is None:
        raise SystemExit("--adapter-dir is required unless --condition base.")
    label = args.run_label or ("base" if args.condition == "base" else f"{args.condition}_seed{args.seed}")
    outputs = planned_outputs(args.output_dir, label)
    refuse_existing(outputs)
    rows = {lang: read_rows(args.eval_dir / f"{lang}.jsonl") for lang in LANGS}
    for lang in LANGS:
        check_example_ids(rows[lang], lang)
        if args.limit:
            rows[lang] = rows[lang][:args.limit]
    expected = len(rows["en"]) if args.limit else args.expected_n
    for lang in LANGS:
        if len(rows[lang]) != expected:
            raise EvaluationIntegrityError(f"{lang}: {len(rows[lang])} evaluation rows, expected {expected}.")
    base_rows = None
    if args.condition != "base" and args.base_results_dir:
        base_rows = {lang: read_rows(args.base_results_dir / f"base_{lang}_per_example.jsonl")
                     for lang in LANGS}
        for lang in LANGS:
            b = base_rows[lang][:len(rows[lang])] if args.limit else base_rows[lang]
            if [r.get("text") for r in b] != [r["text"] for r in rows[lang]]:
                raise EvaluationIntegrityError(f"{lang}: base results are not in evaluation order.")
            base_rows[lang] = b
    provenance = (adapter_provenance(args.adapter_dir, args.condition, args.seed, args.revision)
                  if args.adapter_dir else None)
    config = {"model_id": args.model_id, "revision": args.revision, "max_length": args.max_length,
              "limit": args.limit, "expected_n": expected, "eval_dir": _relative(args.eval_dir),
              "eval_data_sha256": {lang: sha256_file(args.eval_dir / f"{lang}.jsonl") for lang in LANGS},
              "base_results_dir": _relative(args.base_results_dir) if args.base_results_dir else None,
              "scorer": ("scripts/phase5/evaluate_transfer.py:score_extended (same forward call and NLL as score)"
                         if args.extended else "scripts/phase5/evaluate_transfer.py:score"),
              "score_source_sha256": SCORE_SOURCE_SHA256,
              "objective": "[EOS] + text; every text token scored; no terminal EOS"}
    print(json.dumps({"label": label, "outputs": [str(p) for p in outputs],
                      "adapter": provenance, "config": config}, indent=2))
    if args.dry_run:
        print("Dry run: no model loaded, nothing written.")
        return 0

    import platform, subprocess, time
    import peft, transformers
    t0 = time.time()
    device, dtype = device_dtype()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.revision, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    load_check, tokenizer_check = None, None
    if args.adapter_dir and args.extended:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "scripts/phase4_repaired"))
        from extract_representations import load_adapter_verified
        model, load_check = load_adapter_verified(model, args.adapter_dir)
        import hashlib as _hl
        base_tok = _hl.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
        tokenizer_check = {"base_tokenizer_sha256": base_tok}
        if (Path(args.adapter_dir) / "tokenizer.json").is_file():
            ad_tok = AutoTokenizer.from_pretrained(args.adapter_dir)
            tokenizer_check["adapter_tokenizer_sha256"] = _hl.sha256(ad_tok.backend_tokenizer.to_str().encode()).hexdigest()
            tokenizer_check["identical"] = tokenizer_check["adapter_tokenizer_sha256"] == base_tok
            if not tokenizer_check["identical"]:
                raise EvaluationIntegrityError("Adapter tokenizer differs from the base tokenizer.")
    elif args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = None
    summary = {"condition":args.condition,"seed":args.seed,"model_id":args.model_id,
               "revision":args.revision,"device":str(device),"dtype":str(dtype),
               "run_label": label, "adapter": provenance, "evaluation_config": config,
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "transformers": transformers.__version__, "peft": peft.__version__},
               "git_commit": commit, "adapter_load_check": load_check,
               "tokenizer_check": tokenizer_check, "languages":{}}
    contents = {}
    for lang in LANGS:
        fn = score_extended if args.extended else score
        scorer = lambda text: fn(model, tokenizer, text, device, args.max_length)
        scored = score_rows(rows[lang], scorer, lang, expected_n=expected)
        result = corpus_summary(scored)
        if args.extended:
            result.update(extended_summary(scored))
        if base_rows is not None:
            result.update(base_comparison(align_with_base(scored, base_rows[lang], lang), args.seed))
        summary["languages"][lang] = result
        contents[args.output_dir / f"{label}_{lang}_per_example.jsonl"] = "".join(
            json.dumps(rec, ensure_ascii=False) + "\n" for rec in scored)
        print(lang, json.dumps(result))
    if any(summary["languages"][lang]["n"] != expected for lang in LANGS):
        raise EvaluationIntegrityError("Scored example counts do not match; summary not saved.")
    summary["elapsed_seconds"] = time.time() - t0
    out_path = args.output_dir/f"{label}_summary.json"
    contents[out_path] = json.dumps(summary, indent=2, ensure_ascii=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_outputs_atomically(contents)
    print("Saved:", out_path)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
