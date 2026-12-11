"""Model-free planning for the final Phase 7 programme (Experiments A-C).

Everything here reproduces scripts/phase5/train_lora.py exactly and is used
both by the trainer (scripts/phase7/train_phase7.py) and by the schedule-target
script, so the update boundaries a run WILL take can be computed (and
predeclared) without loading the model.

Two update rules:

* ``phase5``      - Phase 5: step when the accumulated predicted tokens reach
                    ``tokens_per_update`` or the budget is reached (multilingual
                    references and the token-shuffled control).
* ``thresholds``  - schedule-matched monolingual runs: exactly ``num_updates``
                    optimizer updates, the k-th taken when the cumulative
                    predicted-token count first reaches k * budget / num_updates.

The learning-rate schedule is always the Phase 5 LambdaLR (linear warm-up then
linear decay) over ``schedule_total_updates`` planned updates; a run that takes
fewer updates (Phase 5 multilingual: 95-96 of 98) simply stops early, exactly
as Phase 5 did.  Matching the update count and the schedule therefore matches
the learning rate at every update.
"""
from __future__ import annotations

import math
import random

LANGS = ("en", "hi", "bn")
PHASE5_STREAM_STRIDE = 1009
MULTI_STREAM_OFFSETS = {lang: i * PHASE5_STREAM_STRIDE for i, lang in enumerate(LANGS)}  # en 0, hi 1009, bn 2018
PHASE5_REFERENCE_BUDGET = 200_000
PHASE5_TOKENS_PER_UPDATE = 2048
PHASE5_WARMUP_RATIO = 0.03
MONO_MATCHED_BUDGET = 66_667


class PlanError(RuntimeError):
    pass


def phase5_schedule(token_budget=PHASE5_REFERENCE_BUDGET, tokens_per_update=PHASE5_TOKENS_PER_UPDATE,
                    warmup_ratio=PHASE5_WARMUP_RATIO):
    """(schedule_total_updates, warmup_updates) exactly as train_lora.py:164-165."""
    total = max(1, math.ceil(token_budget / tokens_per_update))
    warm = max(1, int(total * warmup_ratio))
    return total, warm


def lr_factor(step, total_updates, warmup_updates):
    """train_lora.py:166-168 (multiplier of the peak learning rate at update index ``step``)."""
    if step < warmup_updates:
        return (step + 1) / warmup_updates
    return max(0.0, (total_updates - step) / (total_updates - warmup_updates))


class Phase5Stream:
    """train_lora.py:55-68, verbatim behaviour (recycles after a full pass)."""

    def __init__(self, n_examples, seed):
        if n_examples <= 0:
            raise ValueError("Empty tokenized training split.")
        self.rng = random.Random(seed)
        self.order = list(range(n_examples))
        self.rng.shuffle(self.order)
        self.pos = 0
        self.recycled = False

    def next(self):
        if self.pos >= len(self.order):
            self.rng.shuffle(self.order)
            self.pos = 0
            self.recycled = True
        item = self.order[self.pos]
        self.pos += 1
        return item


def stream_seed(seed, lang, offsets):
    return seed + offsets[lang]


def simulate(n_pred, seed, langs, token_budget, rule, *, tokens_per_update=None, num_updates=None,
             offsets=MULTI_STREAM_OFFSETS, eval_every=50_000):
    """Replay the Phase 5 sampling loop.

    n_pred: {lang: [predicted tokens of example i]} in data-file order (after the
    Phase 5 empty-example filter).  Returns a dict with per-update records, the
    consumed tokens per language, the example indices used per language and the
    validation crossing points.
    """
    langs = list(langs)
    if rule not in ("phase5", "thresholds"):
        raise PlanError(f"unknown rule {rule!r}")
    if rule == "phase5" and not tokens_per_update:
        raise PlanError("phase5 rule needs tokens_per_update")
    if rule == "thresholds" and not num_updates:
        raise PlanError("thresholds rule needs num_updates")
    quotas = ({l: token_budget / 3 for l in langs} if len(langs) == 3 else {langs[0]: float(token_budget)})
    for l in langs:
        if sum(n_pred[l]) < quotas[l]:
            raise PlanError(f"{l}: quota {quotas[l]:.0f} exceeds the {sum(n_pred[l])} available tokens "
                            "(examples would be recycled)")
    streams = {l: Phase5Stream(len(n_pred[l]), stream_seed(seed, l, offsets)) for l in langs}
    consumed = {l: 0 for l in langs}
    used = {l: [] for l in langs}
    updates, cur_tokens, cur_by_lang, cur_examples = [], 0, {l: 0 for l in langs}, 0
    total, k, next_eval, eval_marks = 0, 1, eval_every, []
    while total < token_budget:
        active = [l for l in langs if consumed[l] < quotas[l]]
        if not active:
            break
        lang = min(active, key=lambda l: consumed[l] / max(quotas[l], 1))
        idx = streams[lang].next()
        n = n_pred[lang][idx]
        used[lang].append(idx)
        consumed[lang] += n
        total += n
        cur_tokens += n
        cur_by_lang[lang] += n
        cur_examples += 1
        if rule == "phase5":
            step = cur_tokens >= tokens_per_update or total >= token_budget
        else:
            threshold = k * token_budget / num_updates
            step = total >= threshold or total >= token_budget
            if step and k < num_updates and total >= (k + 1) * token_budget / num_updates:
                raise PlanError("one example crossed two update thresholds; reduce num_updates")
        if step:
            updates.append({"tokens": cur_tokens, "tokens_by_language": dict(cur_by_lang),
                            "examples": cur_examples, "cumulative_tokens": total})
            cur_tokens, cur_by_lang, cur_examples = 0, {l: 0 for l in langs}, 0
            k += 1
        if total >= next_eval:
            eval_marks.append({"after_updates": len(updates), "tokens": total,
                               "tokens_by_language": dict(consumed)})
            next_eval += eval_every
    if cur_tokens:  # train_lora.py:243-247 flushes a final partial update
        updates.append({"tokens": cur_tokens, "tokens_by_language": dict(cur_by_lang),
                        "examples": cur_examples, "cumulative_tokens": total, "final_flush": True})
    if any(s.recycled for s in streams.values()):
        raise PlanError("a language stream was exhausted and recycled")
    return {"rule": rule, "seed": seed, "langs": langs, "token_budget": token_budget,
            "updates": updates, "num_updates": len(updates), "total": total, "consumed": consumed,
            "used_indices": used, "eval_marks": eval_marks,
            "stream_seeds": {l: stream_seed(seed, l, offsets) for l in langs}}


def lr_trajectory(num_updates, schedule_total_updates, warmup_updates, peak_lr):
    return [peak_lr * lr_factor(s, schedule_total_updates, warmup_updates) for s in range(num_updates)]
