"""Transfer metrics, validation and seed-level statistics (Phase 5 matrix, Phase 7).

Definitions (corpus level, per evaluation language B):

    BPB_B(model)        = sum_i NLL_i / (ln 2 * sum_i bytes_i)       over FLORES devtest
    T_{A->B}            = BPB_B(base) - BPB_B(adapter trained on A)  (positive = better)
    T^specific_{A->B}   = T_{A->B} - T_{control->B}

T^specific is an operational, control-adjusted quantity.  It equals
"language-specific transfer" only under the assumption that the control
reproduces every shared effect of training (format, domain, optimisation,
schedule) and nothing language-specific; it is not a causal effect.

Uncertainty: the training seed is the unit of replication.  Seed-level
summaries use the t distribution (n-1 df).  The FLORES-document bootstrap is a
secondary measure of evaluation-sample uncertainty for a fixed trained model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

LN2 = math.log(2.0)
LANGS = ("en", "hi", "bn")


class EvalValidationError(RuntimeError):
    pass


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def validate_eval_rows(rows, expected_texts, label):
    """Fail unless rows are complete, ordered, finite and byte-consistent."""
    if len(rows) != len(expected_texts):
        raise EvalValidationError(f"{label}: {len(rows)} rows, expected {len(expected_texts)}")
    for i, (r, t) in enumerate(zip(rows, expected_texts)):
        if r.get("text") != t:
            raise EvalValidationError(f"{label}: text mismatch at position {i}")
        if "position" in r and r["position"] != i:
            raise EvalValidationError(f"{label}: position field {r['position']} at row {i}")
        if not (math.isfinite(r["nll_nats"]) and r["nll_nats"] > 0):
            raise EvalValidationError(f"{label}: invalid NLL at position {i}")
        if r["utf8_bytes"] != len(t.encode("utf-8")):
            raise EvalValidationError(f"{label}: byte count mismatch at position {i}")
    return rows


def corpus_bpb(rows):
    nll = sum(r["nll_nats"] for r in rows)
    nbytes = sum(r["utf8_bytes"] for r in rows)
    return nll / (LN2 * nbytes)


def mean_sentence_bpb(rows):
    return float(np.mean([r["nll_nats"] / (LN2 * r["utf8_bytes"]) for r in rows]))


def paired_corpus_delta(base_rows, model_rows):
    """Corpus BPB(base) - BPB(model) on identical, aligned sentences."""
    if [r["text"] for r in base_rows] != [r["text"] for r in model_rows]:
        raise EvalValidationError("paired rows are not aligned")
    return corpus_bpb(base_rows) - corpus_bpb(model_rows)


def document_bootstrap_delta(base_rows, model_rows, groups, n_boot=2000, seed=0):
    """Percentile 95% CI of the corpus BPB difference, resampling whole documents."""
    if [r["text"] for r in base_rows] != [r["text"] for r in model_rows]:
        raise EvalValidationError("paired rows are not aligned")
    groups = np.asarray(groups)
    labels, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
                       for _ in range(n_boot)])
    w = counts[:, inverse].astype(np.float64)                     # (B, n)
    nb = np.array([r["nll_nats"] for r in base_rows])
    nm = np.array([r["nll_nats"] for r in model_rows])
    by = np.array([r["utf8_bytes"] for r in base_rows], dtype=np.float64)
    deltas = (w @ (nb - nm)) / (LN2 * (w @ by))
    return [float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))]


def seed_stats(values, alpha=0.05):
    """Mean, SD, t-based CI and one-sample t-test against 0 over seeds."""
    from scipy import stats

    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    n = len(v)
    out = {"n_seeds": n, "per_seed": [float(x) for x in v],
           "mean": float(v.mean()) if n else None,
           "sd": float(v.std(ddof=1)) if n > 1 else None,
           "n_positive": int((v > 0).sum()), "n_negative": int((v < 0).sum())}
    if n > 1 and out["sd"] > 0:
        se = out["sd"] / math.sqrt(n)
        tcrit = float(stats.t.ppf(1 - alpha / 2, n - 1))
        t = out["mean"] / se
        out.update({"ci95_low": out["mean"] - tcrit * se, "ci95_high": out["mean"] + tcrit * se,
                    "t": float(t), "df": n - 1, "p_two_sided": float(2 * stats.t.sf(abs(t), n - 1)),
                    "cohens_dz": out["mean"] / out["sd"]})
    else:
        out.update({"ci95_low": None, "ci95_high": None, "t": None, "df": n - 1 if n else None,
                    "p_two_sided": None, "cohens_dz": None})
    return out


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (None entries are passed through)."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    order = sorted(idx, key=lambda i: pvalues[i])
    adj = [None] * len(pvalues)
    running = 0.0
    m = len(order)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def decompose(total, control):
    """Per-seed control-adjusted transfer.

    total, control: {seed: T}.  Paired by seed when every seed is present in
    both; otherwise returns the difference of seed means with a Welch CI.
    """
    from scipy import stats

    common = sorted(set(total) & set(control))
    if common and set(total) == set(control):
        diffs = {s: total[s] - control[s] for s in common}
        return {"pairing": "paired by seed", "per_seed": diffs, **seed_stats(list(diffs.values()))}
    a = np.asarray(list(total.values()), dtype=np.float64)
    b = np.asarray(list(control.values()), dtype=np.float64)
    diff = float(a.mean() - b.mean())
    out = {"pairing": "unpaired (seed sets differ)", "mean": diff, "n_total": len(a), "n_control": len(b)}
    if len(a) > 1 and len(b) > 1:
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)) if se > 0 else None
        if df:
            tcrit = float(stats.t.ppf(0.975, df))
            out.update({"ci95_low": diff - tcrit * se, "ci95_high": diff + tcrit * se, "df_welch": df})
    return out


def flores_devtest_documents(root):
    """Document (URL) per FLORES devtest position, verified against the EN eval file."""
    raw = read_jsonl(Path(root) / "data/raw/flores200/en-hi/devtest.jsonl")
    ev = read_jsonl(Path(root) / "data/processed/phase5/eval/flores_devtest/en.jsonl")
    if [r["sentence_eng_Latn"].strip() for r in raw] != [r["text"].strip() for r in ev]:
        raise EvalValidationError("FLORES devtest order differs from the evaluation file")
    return [r["URL"] for r in raw]
