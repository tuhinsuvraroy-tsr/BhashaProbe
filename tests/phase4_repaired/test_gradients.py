"""Gradient tests on a tiny random Qwen3 model (CPU, float32, no download)."""
import json
import unittest

import numpy as np
import torch

from ._helpers import (ROOT, FakeTokenizer, load_phase5_train_module, synthetic_examples,
                      tiny_model)
import gradients_lib as gl
from p4r_common import (LANGS, Stream, phase5_lora_config, seed_all, tokenize_texts)
from peft import get_peft_model


def lora_model(seed=0):
    seed_all(seed)
    return get_peft_model(tiny_model(seed), phase5_lora_config())


def make_blocks(seed, n_blocks=2, block_tokens=40):
    return {l: gl.build_blocks(synthetic_examples(l, 60, seed=100 + i), n_blocks,
                               block_tokens, seed=seed * 7919 + i)
            for i, l in enumerate(LANGS)}


def warm(model, seed, updates=3, tokens_per_update=40):
    train = {l: synthetic_examples(l, 200, seed=i) for i, l in enumerate(LANGS)}
    return gl.warmup(model, train, seed, updates, tokens_per_update, lr=2e-3,
                     weight_decay=0.01, schedule_total_updates=98,
                     schedule_warmup_updates=2, gradient_checkpointing=False)


def pipeline(seed):
    model = lora_model(seed)
    warm(model, seed)
    named = gl.lora_named_params(model)
    return gl.run_measurement(model, named, make_blocks(seed))


class TestPhase5Equivalence(unittest.TestCase):
    def test_lora_config_matches_phase5(self):
        cfg = phase5_lora_config()
        self.assertEqual((cfg.r, cfg.lora_alpha, cfg.lora_dropout, cfg.bias),
                         (8, 16, 0.05, "none"))
        self.assertEqual(set(cfg.target_modules), {"q_proj", "v_proj"})
        self.assertIsNone(cfg.layers_to_transform)  # all layers, as in Phase 5
        saved = sorted((ROOT / "results" / "phase5").glob("*/seed_*/final_*/adapter_config.json"))
        if saved:  # read-only comparison with a real Phase 5 adapter
            p5 = json.loads(saved[0].read_text())
            self.assertEqual((p5["r"], p5["lora_alpha"], p5["lora_dropout"]),
                             (cfg.r, cfg.lora_alpha, cfg.lora_dropout))
            self.assertEqual(set(p5["target_modules"]), set(cfg.target_modules))

    def test_tokenization_matches_phase5(self):
        p5 = load_phase5_train_module()
        tok = FakeTokenizer()
        texts = ["short", "a somewhat longer sentence here", "x" * 40, "mid length"]
        p5_ids, p5_stats = p5.tokenize_rows([{"text": t} for t in texts], tok, 16)
        ours, stats = tokenize_texts(texts, tok, 16, "truncate")
        self.assertEqual([e["ids"] for e in ours], p5_ids)
        self.assertEqual(stats["truncated"], p5_stats["truncated_examples"])
        self.assertEqual(stats["predicted_tokens"], p5_stats["predicted_tokens"])
        excl, s2 = tokenize_texts(texts, tok, 16, "exclude")
        self.assertEqual(s2["excluded"], stats["truncated"])
        self.assertTrue(all(len(e["ids"]) <= 16 for e in excl))
        self.assertEqual(s2["truncated"], 0)

    def test_stream_matches_phase5_and_refuses_recycling(self):
        p5 = load_phase5_train_module()
        ex = list(range(25))
        a, b = p5.Stream(ex, 1051), Stream(ex, 1051)
        self.assertEqual([a.next() for _ in ex], [b.next() for _ in ex])
        with self.assertRaises(RuntimeError):
            b.next()


class TestBlocks(unittest.TestCase):
    def test_exact_equal_budget_and_no_reuse(self):
        blocks = make_blocks(seed=3, n_blocks=4, block_tokens=37)
        for lang in LANGS:
            self.assertEqual(len(blocks[lang]), 4)
            for blk in blocks[lang]:
                self.assertEqual(sum(i["n_pred"] for i in blk), 37)
                for item in blk:
                    self.assertEqual(len(item["ids"]) - 1, item["n_pred"])
                    self.assertEqual(item["cut"], item["n_pred"] < item["full_n_pred"])
            used = [i["index"] for blk in blocks[lang] for i in blk]
            self.assertEqual(len(used), len(set(used)))

    def test_insufficient_pool_raises(self):
        with self.assertRaises(ValueError):
            gl.build_blocks(synthetic_examples("en", 3, 0), 5, 100, seed=0)


class TestGradients(unittest.TestCase):
    def test_lora_shapes(self):
        result = pipeline(seed=5)
        names, shapes = result["names"], result["shapes"]
        self.assertEqual(len(names), 2 * 2 * 2)  # layers x {q,v} x {A,B}
        expected = {("q_proj", "lora_A"): [8, 32], ("q_proj", "lora_B"): [32, 8],
                    ("v_proj", "lora_A"): [8, 32], ("v_proj", "lora_B"): [16, 8]}
        layers = set()
        for n, s in zip(names, shapes):
            info = gl.parse_param_name(n)
            layers.add(info["layer"])
            self.assertEqual(s, expected[(info["module"], info["lora"])], n)
        self.assertEqual(layers, {0, 1})
        self.assertEqual(result["grams_blocks"].shape, (2, len(names), 3, 3))
        self.assertEqual(result["grams_total"].shape, (len(names), 3, 3))
        for lang in LANGS:
            for n, s in zip(names, shapes):
                self.assertEqual(list(result["aggregate"][lang][n].shape), s)
        flat = gl.flatten_aggregate(result["aggregate"], names)
        self.assertEqual(flat["en"].shape, (sum(int(np.prod(s)) for s in shapes),))

    def test_lora_A_is_zero_at_initialisation(self):
        """Documents the original Phase 4 bug and that the guards catch it."""
        model = lora_model(0)
        with self.assertRaises(gl.DegenerateGradientError):
            gl.assert_lora_nondegenerate(model)
        named = gl.lora_named_params(model)
        grads, _ = gl.measure_block(model, named, make_blocks(0)["en"][0])
        for n, g in grads.items():
            if "lora_A" in n:
                self.assertEqual(float(g.abs().max()), 0.0, n)
            else:
                self.assertGreater(float(g.norm()), 0.0, n)
        result = gl.run_measurement(model, named, make_blocks(0))
        with self.assertRaises(gl.DegenerateGradientError):
            gl.ensure_finite_positive_norms(result["grams_total"], result["names"])

    def test_nonzero_norms_after_warmup(self):
        model = lora_model(1)
        stats = warm(model, 1)
        self.assertEqual(stats["updates"], 3)
        gl.assert_lora_nondegenerate(model)
        result = gl.run_measurement(model, gl.lora_named_params(model), make_blocks(1))
        self.assertTrue(gl.ensure_finite_positive_norms(result["grams_total"], result["names"]))
        for b in range(result["grams_blocks"].shape[0]):
            for t in range(len(result["names"])):
                self.assertTrue((np.diag(result["grams_blocks"][b, t]) > 0).all())
        self.assertTrue((result["tokens"] == 40).all())

    def test_full_weight_reference(self):
        model = tiny_model(2)
        named = gl.select_full_weight_params(model, [1])
        self.assertEqual([gl.parse_param_name(n)["module"] for n, _ in named],
                         ["q_proj", "v_proj"])
        self.assertEqual([list(p.shape) for _, p in named], [[32, 32], [16, 32]])
        self.assertEqual(sum(p.requires_grad for p in model.parameters()), 2)
        result = gl.run_measurement(model, named, make_blocks(2))
        self.assertTrue(gl.ensure_finite_positive_norms(result["grams_total"], result["names"]))
        with self.assertRaises(ValueError):
            gl.select_full_weight_params(tiny_model(2), [7])

    def test_gram_and_cosine_are_exact(self):
        model = tiny_model(4)
        named = gl.select_full_weight_params(model, [0])
        blocks = make_blocks(4, n_blocks=1)
        grads = {l: gl.measure_block(model, named, blocks[l][0])[0] for l in LANGS}
        names = [n for n, _ in named]
        g = gl.gram_per_tensor(grads, names).sum(0)
        vec = {l: torch.cat([grads[l][n].reshape(-1).double() for n in names]) for l in LANGS}
        direct = float(torch.nn.functional.cosine_similarity(vec["en"], vec["hi"], dim=0))
        self.assertAlmostEqual(gl.cosine_from_gram(g)[0, 1], direct, places=10)


class TestSeedConsistency(unittest.TestCase):
    def test_same_seed_reproduces_exactly(self):
        a, b = pipeline(seed=11), pipeline(seed=11)
        self.assertEqual(a["state_hash"], b["state_hash"])
        np.testing.assert_array_equal(a["grams_total"], b["grams_total"])
        np.testing.assert_array_equal(a["grams_blocks"], b["grams_blocks"])

    def test_different_seed_differs(self):
        a, b = pipeline(seed=11), pipeline(seed=12)
        self.assertNotEqual(a["state_hash"], b["state_hash"])
        self.assertFalse(np.allclose(a["grams_total"], b["grams_total"]))

    def test_measurement_does_not_change_model_state(self):
        model = lora_model(3)
        warm(model, 3)
        named = gl.lora_named_params(model)
        before = gl.state_hash(named)
        result = gl.run_measurement(model, named, make_blocks(3))
        self.assertEqual(result["state_hash"], before)
        self.assertEqual(gl.state_hash(named), before)


if __name__ == "__main__":
    unittest.main()
