"""Tests for the final Phase 7 programme components (synthetic data, tiny random models; CPU only).

Real-model checks are separate: scripts/phase7/check_trainer_equivalence.py
(trainer equivalence with Phase 5, thresholds rule, token-id input, LoRA
initialisation) and the extended-evaluator reproduction of Phase 5 NLLs.
"""
import json
import math
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from ._helpers import ROOT

for p in (ROOT / "scripts" / "phase7", ROOT / "scripts" / "phase5", ROOT / "scripts" / "phase6",
          ROOT / "scripts" / "phase4_repaired"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import p7_plan as plan  # noqa: E402


def lengths(n, seed, lo=3, hi=60):
    rng = random.Random(seed)
    return [rng.randint(lo, hi) for _ in range(n)]


class TestPlan(unittest.TestCase):
    def test_phase5_schedule_constants(self):
        self.assertEqual(plan.phase5_schedule(), (98, 2))

    def test_lr_trajectory_matches_torch_lambdalr(self):
        import torch
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([p], lr=2e-4)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: plan.lr_factor(s, 98, 2))
        got = []
        for _ in range(96):
            got.append(sch.get_last_lr()[0]); opt.step(); sch.step()
        want = plan.lr_trajectory(96, 98, 2, 2e-4)
        self.assertTrue(all(abs(a - b) < 1e-15 for a, b in zip(got, want)))
        self.assertAlmostEqual(want[0], 1e-4); self.assertAlmostEqual(want[1], 2e-4)

    def test_stream_is_phase5_stream(self):
        import train_lora as p5
        ex = [[1, i] for i in range(37)]
        a, b = p5.Stream(ex, 1051), plan.Phase5Stream(37, 1051)
        self.assertEqual([a.next()[1] for _ in range(37)], [b.next() for _ in range(37)])

    def test_thresholds_rule_gives_exact_update_count(self):
        n_pred = {"hi": lengths(2000, 1)}
        for n_updates in (5, 33, 95, 96):
            sim = plan.simulate(n_pred, 42, ["hi"], 20000, "thresholds", num_updates=n_updates)
            self.assertEqual(sim["num_updates"], n_updates)
            self.assertGreaterEqual(sim["total"], 20000)
            cum = [u["cumulative_tokens"] for u in sim["updates"]]
            for k, c in enumerate(cum, start=1):
                self.assertGreaterEqual(c, k * 20000 / n_updates)

    def test_two_thresholds_in_one_example_is_an_error(self):
        with self.assertRaises(plan.PlanError):
            plan.simulate({"en": [500] * 100}, 1, ["en"], 10000, "thresholds", num_updates=40)

    def test_recycling_is_refused(self):
        with self.assertRaises(plan.PlanError):
            plan.simulate({"en": [10] * 5}, 1, ["en"], 1000, "thresholds", num_updates=2)

    def test_phase5_rule_equals_phase6_replay(self):
        import train_pcgrad as tp
        n_pred = {l: lengths(3000, i) for i, l in enumerate(plan.LANGS)}
        examples = {l: [{"index": i, "n_pred": n, "ids": [1] * (n + 1)} for i, n in enumerate(n_pred[l])]
                    for l in plan.LANGS}
        ours = plan.simulate(n_pred, 7, plan.LANGS, 60000, "phase5", tokens_per_update=2048)
        theirs = tp.replay_phase5_multi(examples, 7, 60000, 2048, 50000)
        self.assertEqual(ours["num_updates"], len(theirs["updates"]))
        self.assertEqual(ours["consumed"], theirs["consumed"])
        self.assertEqual([u["tokens"] for u in ours["updates"]],
                         [sum(e["n_pred"] for _, e in u) for u in theirs["updates"]])

    def test_monolingual_stream_matches_multilingual_language_order(self):
        n_pred = {l: lengths(3000, i) for i, l in enumerate(plan.LANGS)}
        multi = plan.simulate(n_pred, 11, plan.LANGS, 60000, "phase5", tokens_per_update=2048)
        mono = plan.simulate(n_pred, 11, ["hi"], 20000, "thresholds", num_updates=multi["num_updates"])
        k = min(len(mono["used_indices"]["hi"]), len(multi["used_indices"]["hi"]))
        self.assertEqual(mono["used_indices"]["hi"][:k], multi["used_indices"]["hi"][:k])


class FakeTok:
    """Character tokenizer with offsets (ids 5..44), EOS = 1."""
    eos_token_id = 1
    name_or_path = "fake"

    def encode(self, text, add_special_tokens=False):
        return [5 + (ord(c) % 40) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class TestTokenShuffle(unittest.TestCase):
    def test_multiset_length_determinism_and_refusal(self):
        import build_token_shuffled as bts
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            for split in ("train", "validation"):
                (src / split).mkdir(parents=True)
                for lang in plan.LANGS:
                    with open(src / split / f"{lang}.jsonl", "w") as f:
                        for i in range(20):
                            f.write(json.dumps({"text": f"sentence {i} {lang} abcdefg", "source_id": f"{lang}{i}"}) + "\n")
            import build_token_shuffled as b
            old_root = b.ROOT
            b.ROOT = Path(d)
            try:
                m1 = b.build(Path(d) / "out1", 5, FakeTok(), src=src)
                m2 = b.build(Path(d) / "out2", 5, FakeTok(), src=src)
                m3 = b.build(Path(d) / "out3", 6, FakeTok(), src=src)
                with self.assertRaises(FileExistsError):
                    b.build(Path(d) / "out1", 5, FakeTok(), src=src)
            finally:
                b.ROOT = old_root
            self.assertEqual(m1["files"], m2["files"])
            self.assertNotEqual(m1["files"], m3["files"])
            tok = FakeTok()
            src_rows = [json.loads(l) for l in open(src / "train/hi.jsonl")]
            out_rows = [json.loads(l) for l in open(Path(d) / "out1/train/hi.jsonl")]
            for s, o in zip(src_rows, out_rows):
                ids = tok.encode(s["text"])
                self.assertEqual(Counter(ids), Counter(o["input_ids"]))
                self.assertEqual(len(ids), o["n_tokens"])
            self.assertLess(sum(o["input_ids"] == tok.encode(s["text"]) for s, o in zip(src_rows, out_rows)), 3)

    def test_token_id_loader_applies_phase5_truncation(self):
        import train_phase7 as tr
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            p.write_text(json.dumps({"input_ids": list(range(10, 20))}) + "\n" + json.dumps({"input_ids": []}) + "\n")
            ex, st = tr.load_token_id_rows(p, eos=1, max_length=6)
            self.assertEqual(ex, [[1, 10, 11, 12, 13, 14]])
            self.assertEqual(st, {"examples": 1, "truncated_examples": 1, "predicted_tokens": 5})


class TestExtendedScorer(unittest.TestCase):
    def test_same_nll_as_score_and_correct_first_token(self):
        import torch
        import evaluate_transfer as ev
        from tests.phase6._helpers import tiny_base
        model = tiny_base(0).eval()
        tok = FakeTok()
        for text in ("abc def", "x", "hello world, this is longer"):
            a = ev.score(model, tok, text, torch.device("cpu"), 512)
            b = ev.score_extended(model, tok, text, torch.device("cpu"), 512)
            self.assertEqual(a["nll_nats"], b["nll_nats"])
            ids = [1] + tok.encode(text)
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids])).logits[0, 0].float()
            want = float(-torch.log_softmax(logits, -1)[ids[1]])
            self.assertAlmostEqual(b["first_token_nll_nats"], want, places=5)
            self.assertEqual(b["first_token_utf8_bytes"], len(text[0].encode()))
            self.assertFalse(b["truncated"])
        t = ev.score_extended(model, tok, "a" * 20, torch.device("cpu"), 8)
        self.assertTrue(t["truncated"]); self.assertEqual(t["predicted_tokens"], 7)

    def test_extended_summary_formula(self):
        import evaluate_transfer as ev
        recs = [{"nll_nats": 10.0, "first_token_nll_nats": 4.0, "utf8_bytes": 20, "first_token_utf8_bytes": 5,
                 "predicted_tokens": 6, "truncated": False},
                {"nll_nats": 6.0, "first_token_nll_nats": 2.0, "utf8_bytes": 10, "first_token_utf8_bytes": 5,
                 "predicted_tokens": 4, "truncated": True}]
        s = ev.extended_summary(recs)
        self.assertAlmostEqual(s["bits_per_byte_excluding_first_token"], 10.0 / (math.log(2) * 20))
        self.assertAlmostEqual(s["mean_nll_per_token_excluding_first"], 10.0 / 8)
        self.assertEqual(s["truncated_examples"], 1)


class TestDriverVerification(unittest.TestCase):
    def _fake_run(self, d, updates=4, tokens=100, langs=("hi",)):
        import hashlib
        run = Path(d) / "run"
        ad = run / "final_100_tokens"
        ad.mkdir(parents=True)
        (ad / "adapter_model.safetensors").write_bytes(b"weights")
        h = hashlib.sha256(b"weights").hexdigest()
        (run / "train_log.jsonl").write_text("".join(json.dumps({"update": i}) + "\n" for i in range(updates)))
        (run / "run_manifest.json").write_text(json.dumps({
            "status": "complete", "adapter_dir": ad.name, "optimizer_updates": updates, "tokens_consumed": tokens,
            "tokens_by_language": {l: tokens for l in langs},
            "checkpoint_integrity": {"ok": True, "adapter_model_sha256": h}}))
        return run

    def test_verify_training(self):
        import run_final_programme as rfp
        with tempfile.TemporaryDirectory() as d:
            run = self._fake_run(d)
            self.assertTrue(rfp.verify_training(run, 4, 100, ["hi"])[0])
            self.assertFalse(rfp.verify_training(run, 5, 100, ["hi"])[0])
            self.assertFalse(rfp.verify_training(run, 4, 101, ["hi"])[0])
            self.assertFalse(rfp.verify_training(run, 4, 100, ["en"])[0])
            (run / "final_100_tokens" / "adapter_model.safetensors").write_bytes(b"tampered")
            ok, why = rfp.verify_training(run, 4, 100, ["hi"])
            self.assertFalse(ok); self.assertIn("hash", why)


if __name__ == "__main__":
    unittest.main()
