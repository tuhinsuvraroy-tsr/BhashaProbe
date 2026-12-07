"""Gradient measurement core for the repaired Phase 4 analysis.

Design (fixes for the original ``src/analysis/extract_gradients.py``):

* LoRA gradients are measured only after a shared warm-up (or from a trained
  Phase 5 adapter), so ``lora_B != 0`` and ``lora_A`` receives gradient.
  ``assert_lora_nondegenerate`` aborts otherwise.
* All languages are measured from one frozen model state (no optimizer steps
  during measurement); ``state_hash`` is recorded before and after.
* Each language gets exactly the same number of *predicted* tokens per block.
  The final sentence of a block is cut at the budget; with a causal LM the
  loss on the kept tokens is unaffected by the removed suffix, and every cut is
  recorded.  Examples are never reused.
* The gradient for a block is the mean per-predicted-token gradient
  (token-weighted, like Phase 5 accumulation), accumulated in float32.
* Only pairwise inner products are stored per tensor (Gram matrices), from
  which cosines/norms for any grouping (global, layer, module, LoRA A/B) are
  exact.  The aggregate (all-block) gradients can optionally be saved raw.
"""
from __future__ import annotations

import hashlib
import math
import random
import re

import numpy as np
import torch

from p4r_common import LANGS, Stream

PARAM_RE = re.compile(r"layers\.(\d+)\..*?(q_proj|v_proj)(?:\.(lora_[AB]))?")


class DegenerateGradientError(RuntimeError):
    pass


# ----------------------------------------------------------------------------
# Blocks with exactly equal predicted-token budgets
# ----------------------------------------------------------------------------
def build_blocks(examples, n_blocks: int, block_tokens: int, seed: int):
    """Partition shuffled examples into ``n_blocks`` blocks of exactly
    ``block_tokens`` predicted tokens each.  No example is used twice.

    Returns a list of blocks; each block is a list of items
    {"index", "ids", "n_pred", "full_n_pred", "cut"}.
    """
    if n_blocks <= 0 or block_tokens <= 0:
        raise ValueError("n_blocks and block_tokens must be positive.")
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    blocks, current, filled, pos = [], [], 0, 0
    while len(blocks) < n_blocks:
        if pos >= len(order):
            available = sum(e["n_pred"] for e in examples)
            raise ValueError(
                f"Insufficient data: need {n_blocks * block_tokens} predicted tokens, "
                f"pool has {available}; examples are never reused.")
        ex = examples[order[pos]]
        pos += 1
        room = block_tokens - filled
        if ex["n_pred"] <= room:
            item = {"index": ex["index"], "ids": ex["ids"], "n_pred": ex["n_pred"],
                    "full_n_pred": ex["n_pred"], "cut": False}
        else:
            item = {"index": ex["index"], "ids": ex["ids"][: room + 1], "n_pred": room,
                    "full_n_pred": ex["n_pred"], "cut": True}
        current.append(item)
        filled += item["n_pred"]
        if filled == block_tokens:
            blocks.append(current)
            current, filled = [], 0
    return blocks


def block_stats(blocks):
    return [{"examples": len(b), "predicted_tokens": sum(i["n_pred"] for i in b),
             "cut_examples": sum(i["cut"] for i in b),
             "tokens_removed_by_cut": sum(i["full_n_pred"] - i["n_pred"] for i in b)}
            for b in blocks]


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
def parse_param_name(name: str):
    m = PARAM_RE.search(name)
    if not m:
        return {"layer": None, "module": None, "lora": None}
    return {"layer": int(m.group(1)), "module": m.group(2), "lora": m.group(3)}


def lora_named_params(model):
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable LoRA parameters.")
    bad = [n for n, _ in params if "lora_" not in n]
    if bad:
        raise RuntimeError(f"Unexpected trainable non-LoRA parameters: {bad[:5]}")
    return params


def select_full_weight_params(model, layers):
    """Freeze everything, then enable grad for q_proj/v_proj base weights of
    ``layers`` (list of ints).  Returns [(name, param)]."""
    for p in model.parameters():
        p.requires_grad_(False)
    chosen = []
    for name, p in model.named_parameters():
        info = parse_param_name(name)
        if (info["module"] in ("q_proj", "v_proj") and info["lora"] is None
                and info["layer"] in layers and name.endswith(".weight")):
            p.requires_grad_(True)
            chosen.append((name, p))
    found = {parse_param_name(n)["layer"] for n, _ in chosen}
    missing = sorted(set(layers) - found)
    if missing:
        raise ValueError(f"Layers not found in model: {missing}")
    return chosen


def assert_lora_nondegenerate(model):
    """Raise if any lora_B weight is all zeros (the original Phase 4 failure)."""
    zero = [n for n, p in model.named_parameters()
            if "lora_B" in n and float(p.detach().float().abs().max()) == 0.0]
    if zero:
        raise DegenerateGradientError(
            f"{len(zero)} lora_B tensors are exactly zero (e.g. {zero[0]}); "
            "lora_A gradients would be identically zero. Warm up first.")


def state_hash(named_params) -> str:
    h = hashlib.sha256()
    for name, p in named_params:
        t = p.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Shared multilingual warm-up (Phase 5 multilingual procedure)
# ----------------------------------------------------------------------------
def phase5_lr_lambda(total_updates: int, warmup_updates: int):
    """Phase 5 schedule (train_lora.py:166-168)."""
    def lr_lambda(step):
        if step < warmup_updates:
            return (step + 1) / warmup_updates
        return max(0.0, (total_updates - step) / (total_updates - warmup_updates))
    return lr_lambda


def warmup(model, train_examples, seed, n_updates, tokens_per_update, lr, weight_decay,
           schedule_total_updates, schedule_warmup_updates, clip=1.0,
           gradient_checkpointing=True, stream_seed_stride=1009, log=None):
    """Run ``n_updates`` optimizer updates of balanced EN/HI/BN training.

    Reproduces Phase 5 multilingual training: per-language ``Stream`` seeded
    ``seed + i*stride``, choose the language with the fewest consumed tokens,
    token-weighted accumulation to >= tokens_per_update, clip 1.0, AdamW and
    the Phase 5 LR schedule.  Returns statistics; never recycles examples.
    """
    device = next(model.parameters()).device
    langs = [l for l in LANGS if l in train_examples]
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, phase5_lr_lambda(schedule_total_updates, schedule_warmup_updates))
    streams = {l: Stream(train_examples[l], seed + i * stream_seed_stride)
               for i, l in enumerate(langs)}
    consumed = {l: 0 for l in langs}
    stats = {"updates": 0, "tokens_by_language": consumed, "examples_by_language":
             {l: 0 for l in langs}, "truncated_examples_used": 0, "per_update": []}
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    acc_tokens, acc_nll = 0, 0.0
    while stats["updates"] < n_updates:
        lang = min(langs, key=lambda l: consumed[l])
        ex = streams[lang].next()
        x = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
        if not torch.isfinite(out.loss):
            raise FloatingPointError(f"Non-finite warm-up loss ({lang}).")
        n = ex["n_pred"]
        (out.loss * n).backward()
        acc_tokens += n
        acc_nll += float(out.loss.detach().float()) * n
        consumed[lang] += n
        stats["examples_by_language"][lang] += 1
        stats["truncated_examples_used"] += ex.get("status") == "truncated"
        if acc_tokens >= tokens_per_update:
            for p in trainable:
                if p.grad is not None:
                    p.grad.div_(acc_tokens)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, clip))
            current_lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            record = {"update": stats["updates"], "tokens": acc_tokens,
                      "train_nll_per_token": acc_nll / acc_tokens,
                      "grad_norm_before_clip": grad_norm, "lr": current_lr,
                      "tokens_by_language": dict(consumed)}
            stats["per_update"].append(record)
            if log is not None:
                log(record)
            stats["updates"] += 1
            acc_tokens, acc_nll = 0, 0.0
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    stats["total_tokens"] = sum(consumed.values())
    return stats


# ----------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------
def measure_block(model, named_params, block):
    """Mean per-predicted-token gradient over one block, float32 on CPU.

    Each example is backpropagated with its *mean* loss and the float32
    gradient is scaled by its token count, avoiding fp16 overflow from
    scaling the loss itself.
    """
    device = next(model.parameters()).device
    acc = {n: torch.zeros(p.shape, dtype=torch.float32, device=p.device)
           for n, p in named_params}
    total = 0
    for item in block:
        for _, p in named_params:
            p.grad = None
        x = torch.tensor([item["ids"]], dtype=torch.long, device=device)
        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
        if not torch.isfinite(out.loss):
            raise FloatingPointError("Non-finite loss during gradient measurement.")
        out.loss.backward()
        n = item["n_pred"]
        for name, p in named_params:
            if p.grad is None:
                continue  # parameter unused for this input: contributes zero
            g = p.grad.detach().float()
            if not torch.isfinite(g).all():
                raise FloatingPointError(f"Non-finite gradient in {name}.")
            acc[name].add_(g, alpha=float(n))
        total += n
    for _, p in named_params:
        p.grad = None
    return {n: (a / total).cpu() for n, a in acc.items()}, total


def gram_per_tensor(grads_by_lang, names, langs=LANGS):
    """(T, L, L) float64 inner products for each tensor."""
    out = np.zeros((len(names), len(langs), len(langs)), dtype=np.float64)
    for t, name in enumerate(names):
        stack = torch.stack([grads_by_lang[l][name].reshape(-1).double() for l in langs])
        out[t] = (stack @ stack.T).numpy()
    return out


def run_measurement(model, named_params, blocks_by_lang, log=None, keep_aggregate=True):
    """Measure every block for every language from one frozen model state."""
    model.eval()
    names = [n for n, _ in named_params]
    n_blocks = len(next(iter(blocks_by_lang.values())))
    if any(len(b) != n_blocks for b in blocks_by_lang.values()):
        raise ValueError("All languages must have the same number of blocks.")
    grams_blocks = np.zeros((n_blocks, len(names), len(LANGS), len(LANGS)))
    tokens = np.zeros((n_blocks, len(LANGS)), dtype=np.int64)
    sums = {l: {n: torch.zeros(p.shape, dtype=torch.float32) for n, p in named_params}
            for l in LANGS}
    hash_before = state_hash(named_params)
    for b in range(n_blocks):
        grads = {}
        for li, lang in enumerate(LANGS):
            grads[lang], tokens[b, li] = measure_block(model, named_params,
                                                       blocks_by_lang[lang][b])
            for n in names:
                sums[lang][n].add_(grads[lang][n])
        grams_blocks[b] = gram_per_tensor(grads, names)
        if log is not None:
            log({"block": b, "tokens": tokens[b].tolist(),
                 "global_norms": np.sqrt(np.diagonal(grams_blocks[b].sum(0))).tolist()})
    hash_after = state_hash(named_params)
    if hash_before != hash_after:
        raise RuntimeError("Model state changed during measurement.")
    aggregate = {l: {n: s / n_blocks for n, s in sums[l].items()} for l in LANGS}
    grams_total = gram_per_tensor(aggregate, names)
    result = {"names": names, "shapes": [list(p.shape) for _, p in named_params],
              "grams_blocks": grams_blocks, "grams_total": grams_total,
              "tokens": tokens, "state_hash": hash_before}
    if keep_aggregate:
        result["aggregate"] = aggregate
    return result


# ----------------------------------------------------------------------------
# Analysis helpers (operate on stored Gram matrices)
# ----------------------------------------------------------------------------
def cosine_from_gram(gram):
    """gram: (L, L) summed over a tensor group -> (L, L) cosine matrix."""
    d = np.sqrt(np.clip(np.diag(gram), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = gram / np.outer(d, d)
    cos[np.outer(d, d) == 0] = np.nan
    return cos


def group_indices(names, key):
    groups = {}
    for i, n in enumerate(names):
        info = parse_param_name(n)
        k = key(info)
        if k is not None:
            groups.setdefault(k, []).append(i)
    return groups


def percentile_ci(values, n_boot=10000, seed=0, level=0.95):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    a = (1 - level) / 2
    return [float(np.quantile(means, a)), float(np.quantile(means, 1 - a))]


def summarize_grams(names, grams_blocks, grams_total, langs=LANGS):
    """Cosine/norm summaries for global, per-module, per-LoRA-part, per-layer."""
    pairs = [(i, j) for i in range(len(langs)) for j in range(i + 1, len(langs))]
    pair_names = [f"{langs[i]}_{langs[j]}" for i, j in pairs]

    def summarize(idx):
        tot = cosine_from_gram(grams_total[idx].sum(0))
        blk = np.stack([cosine_from_gram(grams_blocks[b][idx].sum(0))
                        for b in range(grams_blocks.shape[0])])
        norms_tot = np.sqrt(np.clip(np.diag(grams_total[idx].sum(0)), 0, None))
        out = {"aggregate_cosine": {}, "block_cosine": {}, "aggregate_norm":
               {langs[k]: float(norms_tot[k]) for k in range(len(langs))}}
        for (i, j), pn in zip(pairs, pair_names):
            vals = blk[:, i, j]
            out["aggregate_cosine"][pn] = float(tot[i, j])
            out["block_cosine"][pn] = {
                "values": [float(v) for v in vals],
                "mean": float(np.nanmean(vals)),
                "sd": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else None,
                "negative_fraction": float(np.mean(vals < 0)),
                "bootstrap_95ci_of_mean_over_blocks": percentile_ci(vals),
            }
        return out

    all_idx = list(range(len(names)))
    summary = {"global": summarize(all_idx), "by_module": {}, "by_lora_part": {},
               "by_layer": {}}
    for k, idx in sorted(group_indices(names, lambda i: i["module"]).items()):
        summary["by_module"][k] = summarize(idx)
    for k, idx in sorted(group_indices(names, lambda i: i["lora"]).items()):
        summary["by_lora_part"][k] = summarize(idx)
    for k, idx in sorted(group_indices(names, lambda i: i["layer"]).items()):
        summary["by_layer"][str(k)] = summarize(idx)
    # Conflict statistics over (layer, block) units.
    layer_groups = group_indices(names, lambda i: i["layer"])
    conflict = {}
    for (i, j), pn in zip(pairs, pair_names):
        vals = [cosine_from_gram(grams_blocks[b][idx].sum(0))[i, j]
                for idx in layer_groups.values() for b in range(grams_blocks.shape[0])]
        vals = np.asarray(vals)
        conflict[pn] = {"units": int(len(vals)),
                        "negative_fraction": float(np.mean(vals < 0)) if len(vals) else None,
                        "min_cosine": float(np.nanmin(vals)) if len(vals) else None}
    summary["layer_block_conflict"] = conflict
    summary["pairs"] = pair_names
    return summary


def flatten_aggregate(aggregate, names):
    """{lang: {name: tensor}} -> {lang: float32 1-D array} in ``names`` order."""
    return {l: np.concatenate([aggregate[l][n].reshape(-1).numpy() for n in names])
            .astype(np.float32) for l in aggregate}


def ensure_finite_positive_norms(grams_total, names):
    diag = np.stack([np.diag(g) for g in grams_total])  # (T, L)
    zero = [(names[t], LANGS[l]) for t, l in zip(*np.where(diag <= 0))]
    if zero:
        raise DegenerateGradientError(f"Zero-norm gradient tensors: {zero[:5]}")
    if not np.isfinite(grams_total).all():
        raise FloatingPointError("Non-finite Gram matrix.")
    return True


def safe_sqrt(x):
    return math.sqrt(max(float(x), 0.0))
