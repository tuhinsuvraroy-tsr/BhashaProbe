"""Core functions for BhashaProbe Phase 6A gradient-conflict measurement.

All functions are model-size agnostic so they can be unit-tested on a tiny
random Qwen3 model.  Conventions follow Phase 5 (scripts/phase5/train_lora.py):

* input  = [EOS] + sentence token ids; labels = input ids (HF shifts them), so
  the prepended EOS is never a prediction target and no terminal EOS is scored;
* per-sentence loss = mean NLL over its predicted tokens;
* language gradient = token-weighted mean over sentences
      g = (1/N) * sum_i n_i * grad(loss_i),   N = sum_i n_i,
  accumulated in float32 (the model's forward/backward dtype is unchanged).

Safety: nothing here creates an optimizer or modifies parameters; the
measurement asserts that trainable weights are bit-identical before and after
each language and equal to the checkpoint on disk.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch

LANGS = ("en", "hi", "bn")
PAIRS = (("en", "hi"), ("en", "bn"), ("hi", "bn"))
PARAM_RE = re.compile(r"layers\.(\d+)\..*?(q_proj|v_proj)\.(lora_[AB])")

EXPECTED_LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
                 "target_modules": {"q_proj", "v_proj"}}


class CheckpointError(RuntimeError):
    pass


class StateChangedError(RuntimeError):
    pass


# ----------------------------------------------------------------------------
# Subsets with equal predicted-token budgets
# ----------------------------------------------------------------------------
def build_subsets(examples, n_subsets, tokens_per_subset, seed, lang_index,
                  policy="exact"):
    """Disjoint, deterministic subsets of one language's examples.

    examples: list of {"example_id", "ids", "n_pred", ...} (already formatted,
    over-length sentences already excluded).
    policy="exact": every subset has exactly ``tokens_per_subset`` predicted
    tokens; the final sentence of a subset is cut at the budget (recorded as
    ``cut=True``; with a causal LM this leaves the loss of the kept tokens
    unchanged).  The remainder of a cut sentence is discarded, never reused.
    policy="whole": whole sentences only; a subset stops at the first sentence
    that reaches the budget (total >= budget, recorded).
    """
    if policy not in ("exact", "whole"):
        raise ValueError(f"Unknown budget policy {policy!r}")
    order = list(range(len(examples)))
    random.Random(f"phase6a|seed={seed}|lang={lang_index}").shuffle(order)
    subsets, current, filled, pos = [], [], 0, 0
    while len(subsets) < n_subsets:
        if pos >= len(order):
            have = sum(e["n_pred"] for e in examples)
            raise ValueError(f"Insufficient data: need {n_subsets} x {tokens_per_subset} "
                             f"predicted tokens; pool has {have}. Examples are never reused.")
        ex = examples[order[pos]]
        pos += 1
        room = tokens_per_subset - filled
        if policy == "exact" and ex["n_pred"] > room:
            item = dict(ex, ids=ex["ids"][: room + 1], n_pred=room,
                        full_n_pred=ex["n_pred"], cut=True)
        else:
            item = dict(ex, full_n_pred=ex["n_pred"], cut=False)
        current.append(item)
        filled += item["n_pred"]
        if filled >= tokens_per_subset:
            subsets.append(current)
            current, filled = [], 0
    return subsets


def subset_record(subset):
    return {"examples": len(subset),
            "predicted_tokens": int(sum(i["n_pred"] for i in subset)),
            "cut_examples": int(sum(i["cut"] for i in subset)),
            "tokens_removed_by_cut": int(sum(i["full_n_pred"] - i["n_pred"] for i in subset)),
            "example_ids": [i["example_id"] for i in subset],
            "cut_example_ids": [i["example_id"] for i in subset if i["cut"]]}


# ----------------------------------------------------------------------------
# Checkpoint verification (file level; no model needed)
# ----------------------------------------------------------------------------
def expected_lora_shapes(hidden_size, num_heads, num_kv_heads, head_dim, r=8):
    q_out, v_out = num_heads * head_dim, num_kv_heads * head_dim
    return {("q_proj", "lora_A"): [r, hidden_size], ("q_proj", "lora_B"): [q_out, r],
            ("v_proj", "lora_A"): [r, hidden_size], ("v_proj", "lora_B"): [v_out, r]}


def verify_checkpoint_files(adapter_dir, num_layers, shapes, expected_revision=None,
                            expected_condition=None, expected_seed=None):
    """Return a report; raise CheckpointError on any mismatch."""
    from safetensors.numpy import load_file

    adapter_dir = Path(adapter_dir)
    if not adapter_dir.is_dir():
        siblings = sorted(str(p) for p in adapter_dir.parent.parent.glob("seed_*/final_*")) \
            if adapter_dir.parent.parent.exists() else []
        raise CheckpointError(f"Checkpoint directory does not exist: {adapter_dir}. "
                              f"Existing final checkpoints for this condition: {siblings}")
    report = {"path": str(adapter_dir.resolve())}
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    got = {"r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "lora_dropout": cfg["lora_dropout"],
           "target_modules": set(cfg["target_modules"])}
    if got != EXPECTED_LORA:
        raise CheckpointError(f"adapter_config {got} != Phase 5 {EXPECTED_LORA}")
    if cfg.get("layers_to_transform") not in (None, []):
        raise CheckpointError("Adapter is restricted to a subset of layers.")
    report["adapter_config"] = {k: (sorted(v) if isinstance(v, set) else v)
                                for k, v in got.items()}
    meta_path = adapter_dir / "run_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if meta is None:
        raise CheckpointError("run_metadata.json missing from checkpoint.")
    report["phase5_run_metadata"] = meta
    if expected_revision and meta.get("model_revision") != expected_revision:
        raise CheckpointError(f"Checkpoint revision {meta.get('model_revision')} != "
                              f"{expected_revision}")
    if expected_condition and meta.get("condition") != expected_condition:
        raise CheckpointError(f"Checkpoint condition {meta.get('condition')} != "
                              f"{expected_condition}")
    if expected_seed is not None and meta.get("seed") != expected_seed:
        raise CheckpointError(f"Checkpoint training seed {meta.get('seed')} != {expected_seed}")
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    seen = set()
    for key, arr in tensors.items():
        m = PARAM_RE.search(key)
        if not m:
            raise CheckpointError(f"Unexpected tensor in adapter: {key}")
        layer, module, part = int(m.group(1)), m.group(2), m.group(3)
        if list(arr.shape) != shapes[(module, part)]:
            raise CheckpointError(f"{key}: shape {list(arr.shape)} != {shapes[(module, part)]}")
        if not np.isfinite(arr).all():
            raise CheckpointError(f"{key}: non-finite values.")
        if part == "lora_B" and not np.any(arr):
            raise CheckpointError(f"{key}: lora_B is all zeros (degenerate adapter).")
        seen.add((layer, module, part))
    expected = {(l, m, p) for l in range(num_layers) for (m, p) in shapes}
    if seen != expected:
        raise CheckpointError(f"Adapter covers {len(seen)} tensors; expected {len(expected)} "
                              f"(missing: {sorted(expected - seen)[:4]}).")
    report["tensor_count"] = len(tensors)
    report["value_count"] = int(sum(a.size for a in tensors.values()))
    report["dtypes"] = sorted({str(a.dtype) for a in tensors.values()})
    report["adapter_sha256"] = sha256_file(adapter_dir / "adapter_model.safetensors")
    return report


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_model_matches_checkpoint(model, adapter_dir):
    """Exact equality between in-memory adapter weights and the saved file."""
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    live = get_peft_model_state_dict(model)
    if set(saved) != set(live):
        raise StateChangedError(f"Adapter key sets differ: {sorted(set(saved) ^ set(live))[:4]}")
    for key, value in saved.items():
        cur = live[key].detach().to("cpu")
        if cur.dtype != value.dtype or not torch.equal(cur, value):
            raise StateChangedError(f"In-memory adapter differs from checkpoint at {key}.")
    return len(saved)


# ----------------------------------------------------------------------------
# Parameters and hashing
# ----------------------------------------------------------------------------
def trainable_lora_params(model):
    """Ordered [(name, param)] of LoRA parameters; every other parameter must
    be frozen."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n, _ in named if "lora_" not in n]
    if bad:
        raise RuntimeError(f"Non-LoRA parameters require grad: {bad[:4]}")
    if not named:
        raise RuntimeError("No trainable LoRA parameters (load with is_trainable=True).")
    return named


def parse_param(name):
    m = PARAM_RE.search(name)
    if not m:
        raise ValueError(f"Unrecognised LoRA parameter name: {name}")
    return {"layer": int(m.group(1)), "module": m.group(2), "part": m.group(3)}


def tensor_hash(named_params):
    h = hashlib.sha256()
    for name, p in named_params:
        t = p.detach().to("cpu").contiguous()
        h.update(name.encode()); h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def frozen_params(model):
    return [(n, p) for n, p in model.named_parameters() if not p.requires_grad]


# ----------------------------------------------------------------------------
# Gradient measurement
# ----------------------------------------------------------------------------
def language_gradient(model, named_params, examples):
    """Token-weighted mean gradient of the Phase 5 causal-LM objective.

    Returns (flat float32 numpy vector in ``named_params`` order, info) where
    info has total predicted tokens, token-weighted mean loss, and
    ``missing``: {param_name: number of examples where it received no grad}.
    Gradients are cleared before the first and after every example, so no
    other objective can leak in.  No parameter is modified.
    """
    device = next(model.parameters()).device
    for _, p in model.named_parameters():
        p.grad = None
    acc = [torch.zeros(p.shape, dtype=torch.float32, device=p.device) for _, p in named_params]
    missing = {n: 0 for n, _ in named_params}
    total_tokens, total_nll = 0, 0.0
    for ex in examples:
        n = int(ex["n_pred"])
        if n != len(ex["ids"]) - 1 or n < 1:
            raise ValueError(f"Inconsistent example {ex.get('example_id')}: n_pred={n}")
        x = torch.tensor([ex["ids"]], dtype=torch.long, device=device)
        out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
        loss = out.loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss for {ex.get('example_id')}.")
        loss.backward()
        for k, (name, p) in enumerate(named_params):
            if p.grad is None:
                missing[name] += 1
                continue
            g = p.grad.detach().float()
            if not torch.isfinite(g).all():
                raise FloatingPointError(f"Non-finite gradient in {name}.")
            acc[k].add_(g, alpha=float(n))
        for _, p in model.named_parameters():
            p.grad = None
        total_tokens += n
        total_nll += float(loss.detach().float()) * n
        del out, loss
    if total_tokens == 0:
        raise ValueError("No predicted tokens.")
    flat = torch.cat([(a / total_tokens).reshape(-1).cpu() for a in acc]).numpy()
    flat = flat.astype(np.float32, copy=False)
    return flat, {"predicted_tokens": total_tokens,
                  "mean_nll_per_token": total_nll / total_tokens,
                  "examples": len(examples),
                  "missing": {k: v for k, v in missing.items() if v}}


def measure_subset(model, named_params, subset_by_lang, adapter_dir=None):
    """EN, HI, BN gradients from one unchanged model state."""
    model.eval()
    ref = tensor_hash(named_params)
    if adapter_dir is not None:
        assert_model_matches_checkpoint(model, adapter_dir)
    grads, info = {}, {}
    for lang in LANGS:
        grads[lang], info[lang] = language_gradient(model, named_params, subset_by_lang[lang])
        after = tensor_hash(named_params)
        if after != ref:
            raise StateChangedError(f"Trainable weights changed while measuring {lang}.")
        info[lang]["state_hash_after"] = after
    if adapter_dir is not None:
        assert_model_matches_checkpoint(model, adapter_dir)
    return grads, info, ref


# ----------------------------------------------------------------------------
# Metrics (float32 vectors, float64 accumulation)
# ----------------------------------------------------------------------------
def param_layout(named_params):
    names = [n for n, _ in named_params]
    shapes = [list(p.shape) for _, p in named_params]
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return names, shapes, offsets


def scope_indices(names, offsets, predicate):
    """Concatenated flat index ranges for parameters whose parsed name
    satisfies predicate(info)."""
    pieces = [np.arange(offsets[i], offsets[i + 1]) for i, n in enumerate(names)
              if predicate(parse_param(n))]
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int64)


def pair_metrics(a, b):
    """dot, norms, cosine (NaN if either norm is zero), norm ratio a/b,
    negative-cosine indicator (None if cosine undefined)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch {a.shape} vs {b.shape}")
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    dot = float(a64 @ b64)
    na, nb = math.sqrt(float(a64 @ a64)), math.sqrt(float(b64 @ b64))
    cos = dot / (na * nb) if na > 0 and nb > 0 else float("nan")
    ratio = na / nb if nb > 0 else float("nan")
    return {"dot": dot, "norm_a": na, "norm_b": nb, "cosine": cos, "norm_ratio_a_over_b": ratio,
            "negative_cosine": (None if math.isnan(cos) else bool(cos < 0))}


def zero_norm_tensors(grad, names, offsets):
    return [names[i] for i in range(len(names))
            if not np.any(grad[offsets[i]:offsets[i + 1]])]


SCOPES = {
    "all": lambda i: True,
    "q_proj": lambda i: i["module"] == "q_proj",
    "v_proj": lambda i: i["module"] == "v_proj",
    "lora_A": lambda i: i["part"] == "lora_A",
    "lora_B": lambda i: i["part"] == "lora_B",
}


def subset_metrics(grads, names, offsets, subset_index):
    """Whole-model / module / LoRA-part rows and layer x module rows."""
    rows, layer_rows = [], []
    for scope, pred in SCOPES.items():
        idx = scope_indices(names, offsets, pred)
        for a, b in PAIRS:
            m = pair_metrics(grads[a][idx], grads[b][idx])
            rows.append({"subset": subset_index, "comparison": "between_languages",
                         "scope": scope, "pair": f"{a}_{b}", **m})
    layers = sorted({parse_param(n)["layer"] for n in names})
    for layer in layers:
        for module in ("q_proj", "v_proj"):
            idx = scope_indices(names, offsets,
                                lambda i: i["layer"] == layer and i["module"] == module)
            norms = {l: math.sqrt(float(grads[l][idx].astype(np.float64) @
                                        grads[l][idx].astype(np.float64))) for l in LANGS}
            for a, b in PAIRS:
                m = pair_metrics(grads[a][idx], grads[b][idx])
                layer_rows.append({"subset": subset_index, "layer": layer, "module": module,
                                   "pair": f"{a}_{b}", **m,
                                   **{f"norm_{l}": norms[l] for l in LANGS}})
    return rows, layer_rows


def within_language_rows(grads_by_subset, names, offsets):
    """Cosine between subsets of the same language: a sampling-noise
    reference for the between-language cosines."""
    rows = []
    n = len(grads_by_subset)
    for scope, pred in SCOPES.items():
        idx = scope_indices(names, offsets, pred)
        for lang in LANGS:
            for s in range(n):
                for t in range(s + 1, n):
                    m = pair_metrics(grads_by_subset[s][lang][idx], grads_by_subset[t][lang][idx])
                    rows.append({"subset": f"{s}~{t}", "comparison": "within_language",
                                 "scope": scope, "pair": f"{lang}_{lang}", **m})
    return rows


def describe(values):
    v = np.asarray([x for x in values if x is not None and not
                    (isinstance(x, float) and math.isnan(x))], dtype=np.float64)
    if len(v) == 0:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {"n": int(len(v)), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max())}


def aggregate_layer_rows(layer_rows, n_subsets):
    """One row per layer x module x pair with across-subset statistics."""
    groups = {}
    for r in layer_rows:
        groups.setdefault((r["layer"], r["module"], r["pair"]), []).append(r)
    out = []
    for (layer, module, pair), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["subset"])
        if len(rs) != n_subsets:
            raise ValueError(f"Missing subsets for layer {layer} {module} {pair}")
        cos = [r["cosine"] for r in rs]
        neg = [r["negative_cosine"] for r in rs]
        defined = [x for x in neg if x is not None]
        row = {"layer": layer, "module": module, "pair": pair}
        for r in rs:
            row[f"cosine_subset{r['subset']}"] = r["cosine"]
            row[f"dot_subset{r['subset']}"] = r["dot"]
        d = describe(cos)
        row.update({"cosine_mean": d["mean"], "cosine_sd": d["sd"], "cosine_min": d["min"],
                    "cosine_max": d["max"],
                    "negative_cosine_fraction": (sum(defined) / len(defined)) if defined else None,
                    "undefined_cosine_subsets": len(neg) - len(defined)})
        for lang in LANGS:
            row[f"norm_{lang}_mean"] = describe([r[f"norm_{lang}"] for r in rs])["mean"]
        row["norm_ratio_mean"] = describe([r["norm_ratio_a_over_b"] for r in rs])["mean"]
        out.append(row)
    return out
