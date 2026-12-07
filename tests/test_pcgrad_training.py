"""Phase 6B PCGrad training tests (tiny random Qwen3 on CPU; no downloads).

Run:  venv/bin/python -B -m unittest tests/test_pcgrad_training.py -v
"""
import copy
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "tests" / "phase6", ROOT / "scripts" / "phase6", ROOT / "scripts" / "phase4_repaired"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _helpers import synthetic_pool, tiny_base  # noqa: E402  (tests/phase6/_helpers.py)
import train_pcgrad as tp  # noqa: E402
from pcgrad import pcgrad_project  # noqa: E402
from p4r_common import seed_all  # noqa: E402

LANGS = tp.LANGS


def tiny_cfg(budget=600, tpu=120, eval_every=300, at_start=False):
    cfg = tp.load_config(ROOT / "configs" / "phase6" / "pcgrad.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["training"].update(token_budget=budget, tokens_per_update=tpu)
    cfg["validation"].update(every_tokens=eval_every, limit_examples=4, at_start=at_start)
    return cfg


def pools(n=120, seed=0):
    return {l: synthetic_pool(l, n, seed=seed + i) for i, l in enumerate(LANGS)}


def lora_model(seed, dropout=0.05):
    from peft import LoraConfig, get_peft_model

    seed_all(seed)
    return get_peft_model(tiny_base(seed), LoraConfig(
        r=8, lora_alpha=16, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"]))


def randomise_b(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)


def plan_for(cfg, seed=42, pool_seed=0):
    t = cfg["training"]
    return tp.replay_phase5_multi(pools(seed=pool_seed), seed, t["token_budget"],
                                  t["tokens_per_update"], cfg["validation"]["every_tokens"],
                                  t["stream_seed_stride"])


class TestSyntheticPCGrad(unittest.TestCase):
    """Three artificial gradients, two of which conflict."""

    def setUp(self):
        self.g = {"en": torch.tensor([1.0, 0.0, 0.0, 1.0]),
                  "hi": torch.tensor([-1.0, 1.0, 0.0, 0.0]),   # conflicts with en (dot = -1)
                  "bn": torch.tensor([0.0, 0.0, 1.0, 0.5])}    # no conflict with either

    def test_conflicting_component_removed(self):
        for seed in range(5):  # every projection order
            proj, stats = tp.project(self.g, seed, 1e-12)
            self.assertAlmostEqual(float(proj["en"] @ self.g["hi"]), 0.0, places=6)
            self.assertAlmostEqual(float(proj["hi"] @ self.g["en"]), 0.0, places=6)
            removed = self.g["en"] - proj["en"]
            expected = (self.g["en"] @ self.g["hi"]) / (self.g["hi"] @ self.g["hi"]) * self.g["hi"]
            torch.testing.assert_close(removed, expected)
            torch.testing.assert_close(proj["bn"], self.g["bn"])  # untouched
            self.assertEqual(stats["projections"], 2)
            self.assertAlmostEqual(stats["per_task"]["en"]["removed_norm"], 0.5 * math.sqrt(2), places=6)
            self.assertEqual(stats["per_task"]["bn"]["projections"], 0)
            for v in proj.values():
                self.assertTrue(torch.isfinite(v).all())

    def test_matches_pcgrad_module_directly(self):
        _, projected, diag = pcgrad_project([self.g[l] for l in LANGS], seed=3)
        proj, _ = tp.project(self.g, 3, 1e-12)
        for i, l in enumerate(LANGS):
            torch.testing.assert_close(proj[l], projected[i])
        self.assertEqual(sum(d["conflict"] for d in diag), 2)

    def test_no_conflict_means_pcgrad_equals_control(self):
        g = {"en": torch.tensor([1.0, 0.2]), "hi": torch.tensor([0.5, 1.0]),
             "bn": torch.tensor([1.0, 1.0])}
        proj, stats = tp.project(g, 0, 1e-12)
        self.assertEqual(stats["projections"], 0)
        tokens = {"en": 100, "hi": 90, "bn": 110}
        torch.testing.assert_close(tp.aggregate(proj, tokens), tp.aggregate(g, tokens))

    def test_token_weighted_aggregation(self):
        tokens = {"en": 100, "hi": 300, "bn": 600}
        agg = tp.aggregate(self.g, tokens)
        torch.testing.assert_close(agg, 0.1 * self.g["en"] + 0.3 * self.g["hi"] + 0.6 * self.g["bn"])


class TestReplayAndBudget(unittest.TestCase):
    def test_total_budget_respected_and_equal_exposure(self):
        cfg = tiny_cfg(budget=3000, tpu=200)
        plan = plan_for(cfg)
        max_len = max(e["n_pred"] for p in pools().values() for e in p)
        self.assertGreaterEqual(plan["total"], 3000)
        self.assertLess(plan["total"] - 3000, max_len)            # overshoot < one sentence
        self.assertEqual(sum(e["n_pred"] for u in plan["updates"] for _, e in u), plan["total"])
        c = plan["consumed"]
        self.assertEqual(sum(c.values()), plan["total"])
        for l in LANGS:
            self.assertLess(abs(c[l] - 1000), max_len)            # ~budget/3 each, not budget each
        self.assertLessEqual(max(c.values()) - min(c.values()), max_len)
        for u in plan["updates"][:-1]:
            self.assertGreaterEqual(sum(e["n_pred"] for _, e in u), 200)
        for l in LANGS:  # no example used twice
            used = [e["index"] for u in plan["updates"] for lang, e in u if lang == l]
            self.assertEqual(len(used), len(set(used)))

    def test_replay_matches_literal_phase5_loop(self):
        spec = importlib.util.spec_from_file_location("p5", ROOT / "scripts/phase5/train_lora.py")
        p5 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(p5)
        budget, tpu, seed = 2500, 256, 123
        data = pools(seed=5)
        langs = ["en", "hi", "bn"]
        # literal transcription of train_lora.py:171-229 without the model
        quotas = {lang: budget / 3 for lang in langs}
        streams = {lang: p5.Stream([e["ids"] for e in data[lang]], seed + i * 1009)
                   for i, lang in enumerate(langs)}
        consumed = {lang: 0 for lang in langs}
        acc = total = 0
        seq, boundaries = [], []
        while total < budget:
            active = [l for l in langs if consumed[l] < quotas[l]]
            if not active:
                break
            lang = min(active, key=lambda l: consumed[l] / max(quotas[l], 1))
            ids = streams[lang].next()
            n = len(ids) - 1
            seq.append((lang, tuple(ids)))
            acc += n; consumed[lang] += n; total += n
            if acc >= tpu or total >= budget:
                boundaries.append(len(seq)); acc = 0
        plan = tp.replay_phase5_multi(data, seed, budget, tpu, 10 ** 9)
        ours = [(l, tuple(e["ids"])) for u in plan["updates"] for l, e in u]
        self.assertEqual(ours, seq)
        self.assertEqual(list(np.cumsum([len(u) for u in plan["updates"]])), boundaries)
        self.assertEqual(plan["consumed"], consumed)

    def test_eval_marks_reflect_completed_updates(self):
        plan = plan_for(tiny_cfg(budget=3000, tpu=200, eval_every=1000))
        self.assertEqual(len(plan["eval_marks"]), 3)
        max_len = max(e["n_pred"] for p in pools().values() for e in p)
        for k, m in enumerate(plan["eval_marks"], start=1):
            # Phase 5 evaluated right after crossing k*1000 tokens ...
            self.assertGreaterEqual(m["tokens"], 1000 * k)
            self.assertLess(m["tokens"] - 1000 * k, max_len)
            # ... at the parameters produced by the completed updates only
            done = sum(e["n_pred"] for u in plan["updates"][:m["after_updates"]] for _, e in u)
            nxt = sum(e["n_pred"] for u in plan["updates"][:m["after_updates"] + 1] for _, e in u)
            self.assertLessEqual(done, m["tokens"])
            self.assertTrue(done == m["tokens"] or nxt > m["tokens"])


class TestGradientComputation(unittest.TestCase):
    def setUp(self):
        self.model = lora_model(0)
        randomise_b(self.model)
        self.named = tp.trainable_named(self.model)
        cfg = tiny_cfg()
        self.batches = tp.group_update(plan_for(cfg)["updates"][0])

    def test_weights_unchanged_during_per_task_gradients(self):
        before = tp.lora_hash(self.named)
        frozen = [p.detach().clone() for n, p in self.model.named_parameters() if not p.requires_grad]
        grads = {l: tp.language_gradient(self.model, self.named, self.batches[l])[0] for l in LANGS}
        self.assertEqual(tp.lora_hash(self.named), before)
        after = [p for n, p in self.model.named_parameters() if not p.requires_grad]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(frozen, after)))
        self.assertTrue(all(p.grad is None for _, p in self.named))       # cleared between tasks
        for g in grads.values():
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(float(g.norm()), 0)

    def test_weight_change_during_gradient_pass_is_detected(self):
        target = self.named[0][1]

        def mutate(*_):  # must return None: a pre-hook's return value replaces the input
            target.data.add_(1e-3)

        h = self.model.base_model.model.model.layers[0].register_forward_pre_hook(mutate)
        opt = torch.optim.AdamW([p for _, p in self.named], lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        with self.assertRaises(tp.StateChangedError):
            tp.train_update(self.model, self.named, opt, sched, tp.StepCounter(opt), self.batches,
                            "pcgrad", 0, 42, 1.0)
        h.remove()

    def test_exactly_one_optimizer_update_after_projection(self):
        opt = torch.optim.AdamW([p for _, p in self.named], lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        counter = tp.StepCounter(opt)
        before = tp.lora_hash(self.named)
        rec = tp.train_update(self.model, self.named, opt, sched, counter, self.batches,
                              "pcgrad", 0, 42, 1.0)
        self.assertEqual(counter.count, 1)
        self.assertEqual(rec["optimizer_steps_total"], 1)
        self.assertNotEqual(tp.lora_hash(self.named), before)
        self.assertTrue(all(p.grad is None for _, p in self.named))
        for key in ("raw_norm", "raw_pairwise", "projection_count", "projection_per_task",
                    "aggregated_norm_pre_clip", "tokens"):
            self.assertIn(key, rec)
        self.assertEqual(set(rec["tokens"]), set(LANGS))

    def test_control_gradient_equals_phase5_mixed_batch_gradient(self):
        model = lora_model(3, dropout=0.0)
        randomise_b(model, 4)
        named = tp.trainable_named(model)
        update = plan_for(tiny_cfg())["updates"][1]
        batches = tp.group_update(update)
        raw, info = {}, {}
        for l in LANGS:
            raw[l], info[l] = tp.language_gradient(model, named, batches[l])
        ours = tp.aggregate(raw, {l: info[l]["tokens"] for l in LANGS})
        # Phase 5: (loss*n).backward() over the update in sampler order, then / total
        for _, p in named:
            p.grad = None
        total = 0
        for lang, ex in update:
            x = torch.tensor([ex["ids"]])
            out = model(input_ids=x, attention_mask=torch.ones_like(x), labels=x)
            (out.loss * ex["n_pred"]).backward()
            total += ex["n_pred"]
        phase5 = torch.cat([p.grad.reshape(-1) for _, p in named]) / total
        torch.testing.assert_close(ours, phase5, rtol=1e-4, atol=1e-7)

    def test_nonfinite_gradient_raises(self):
        handle = self.named[0][1].register_hook(lambda g: g + float("nan"))
        with self.assertRaises(FloatingPointError):
            tp.language_gradient(self.model, self.named, self.batches["en"])
        handle.remove()

    def test_missing_gradient_is_zero_and_reported(self):
        extra = torch.nn.Parameter(torch.ones(3))
        named = self.named + [("extra.lora_unused", extra)]
        g, info = tp.language_gradient(self.model, named, self.batches["hi"])
        self.assertEqual(info["missing_params"], ["extra.lora_unused"])
        self.assertTrue(torch.equal(g[-3:], torch.zeros(3)))
        self.assertTrue(torch.isfinite(g).all())


class TestEndToEnd(unittest.TestCase):
    def run_method(self, method, seed=42, max_updates=3):
        cfg = tiny_cfg(budget=900, tpu=150, eval_every=300, at_start=True)
        plan = plan_for(cfg, seed=seed)
        val = pools(n=10, seed=99)
        model = lora_model(seed)
        updates, events = [], []
        stats = tp.run_training(model, plan, val, cfg, method, seed, updates.append, events.append,
                                max_updates=max_updates)
        return stats, updates, events, plan

    def test_paired_runs_share_init_data_and_first_gradients(self):
        sc, uc, ec, plan = self.run_method("control")
        sp, up, ep, _ = self.run_method("pcgrad")
        self.assertEqual(sc["initial_lora_sha256"], sp["initial_lora_sha256"])   # identical init
        self.assertEqual(sc["optimizer_steps"], sp["optimizer_steps"])
        self.assertEqual(sc["tokens_by_language"], sp["tokens_by_language"])
        self.assertEqual(uc[0]["tokens"], up[0]["tokens"])
        # same parameters + same dropout RNG => identical raw gradients in update 0
        for l in LANGS:
            self.assertAlmostEqual(uc[0]["raw_norm"][l], up[0]["raw_norm"][l], places=6)
        self.assertFalse(uc[0]["projection_applied"])
        self.assertTrue(up[0]["projection_applied"])
        self.assertEqual(ec[0]["validation_nll"], ep[0]["validation_nll"])     # step-0 validation

    def test_full_tiny_run_counts(self):
        stats, updates, events, plan = self.run_method("pcgrad", max_updates=None)
        self.assertEqual(stats["optimizer_steps"], len(plan["updates"]))
        self.assertEqual(len(updates), len(plan["updates"]))
        self.assertEqual(stats["total_tokens"], plan["total"])
        self.assertEqual(stats["tokens_by_language"], plan["consumed"])
        self.assertEqual([e["after_updates"] for e in events[1:]],
                         [m["after_updates"] for m in plan["eval_marks"]])
        self.assertEqual(updates[-1]["cumulative_tokens"], plan["consumed"])
        self.assertGreaterEqual(plan["total"], 900)
        cfg = tiny_cfg(budget=900, tpu=150)
        lam = tp.phase5_lr_lambda(*tp.schedule_lengths(cfg))
        for u in updates:  # Phase 5 schedule, one scheduler step per update
            self.assertAlmostEqual(u["lr"], 2e-4 * lam(u["update"]))


class TestConfig(unittest.TestCase):
    def test_config_reproduces_phase5_schedule(self):
        cfg = tp.load_config(ROOT / "configs" / "phase6" / "pcgrad.yaml")
        self.assertEqual(tp.schedule_lengths(cfg), (98, 2))
        self.assertEqual(cfg["training"]["token_budget"], 200000)
        self.assertEqual(cfg["model"]["revision"], "1cfa9a7208912126459214e8b04321603b3df60c")
        self.assertEqual((cfg["lora"]["r"], cfg["lora"]["alpha"], cfg["lora"]["dropout"]), (8, 16, 0.05))
        lam = tp.phase5_lr_lambda(98, 2)
        self.assertEqual([lam(0), lam(1), lam(2), lam(98)], [0.5, 1.0, 1.0, 0.0])


class TestNoUndefinedNames(unittest.TestCase):
    """Every global name used by the Phase 6B scripts resolves (catches a broken import
    that would only fail at the end of a multi-hour run, e.g. when saving metadata)."""

    def _undefined(self, module, path):
        import builtins
        import symtable

        known = set(vars(module)) | set(dir(builtins))
        missing = set()

        def walk(table):
            for s in table.get_symbols():
                if (s.is_referenced() and (s.is_global() or table.get_type() == "module")
                        and not s.is_imported() and not s.is_assigned()
                        and s.get_name() not in known):
                    missing.add(f"{table.get_name()}: {s.get_name()}")
            for child in table.get_children():
                walk(child)

        walk(symtable.symtable(Path(path).read_text(encoding="utf-8"), str(path), "exec"))
        return sorted(missing)

    def test_train_pcgrad(self):
        self.assertEqual(self._undefined(tp, tp.__file__), [])

    def test_evaluate_pcgrad(self):
        import evaluate_pcgrad as ep
        self.assertEqual(self._undefined(ep, ep.__file__), [])

    def test_checker_detects_missing_name(self):
        import types
        src = ROOT / "scripts" / "phase6" / "train_pcgrad.py"
        fake = types.ModuleType("fake")
        vars(fake).update({k: v for k, v in vars(tp).items() if k != "environment_info"})
        self.assertIn("main: environment_info", self._undefined(fake, src))


if __name__ == "__main__":
    unittest.main()
