"""Phase 6A gradient-conflict tests (tiny random Qwen3 on CPU; temp dirs only)."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ._helpers import (HEAD_DIM, HEADS, HIDDEN, KV_HEADS, LAYERS, ROOT, load_adapter,
                      save_trained_like_adapter, synthetic_pool)
import gradient_conflict_lib as gc

SHAPES = gc.expected_lora_shapes(HIDDEN, HEADS, KV_HEADS, HEAD_DIM)


def subsets_for(seed=42, n_subsets=3, tokens=48, policy="exact"):
    return {l: gc.build_subsets(synthetic_pool(l, 80, seed=i), n_subsets, tokens, seed, i,
                                policy)
            for i, l in enumerate(gc.LANGS)}


class AdapterCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.adapter = save_trained_like_adapter(Path(self.tmp.name) / "ckpt")
        self.model = load_adapter(self.adapter)
        self.named = gc.trainable_lora_params(self.model)

    def tearDown(self):
        self.tmp.cleanup()


class TestNonZeroGradients(AdapterCase):
    def test_all_lora_tensors_have_nonzero_gradient(self):
        subs = subsets_for()
        grads, info, _ = gc.measure_subset(self.model, self.named,
                                           {l: subs[l][0] for l in gc.LANGS}, self.adapter)
        names, _, offsets = gc.param_layout(self.named)
        for lang in gc.LANGS:
            self.assertEqual(gc.zero_norm_tensors(grads[lang], names, offsets), [], lang)
            for part in ("lora_A", "lora_B"):
                idx = gc.scope_indices(names, offsets, gc.SCOPES[part])
                self.assertGreater(float(np.linalg.norm(grads[lang][idx])), 0.0)
            self.assertEqual(info[lang]["missing"], {})
            self.assertEqual(grads[lang].dtype, np.float32)

    def test_degenerate_adapter_is_detected(self):
        zero_dir = save_trained_like_adapter(Path(self.tmp.name) / "zero", zero_b=True)
        with self.assertRaisesRegex(gc.CheckpointError, "all zeros"):
            gc.verify_checkpoint_files(zero_dir, LAYERS, SHAPES)
        model = load_adapter(zero_dir)
        named = gc.trainable_lora_params(model)
        names, _, offsets = gc.param_layout(named)
        g, _ = gc.language_gradient(model, named, subsets_for()["en"][0])
        zeros = gc.zero_norm_tensors(g, names, offsets)
        self.assertEqual(sorted(zeros), sorted(n for n in names if "lora_A" in n))


class TestCheckpointVerification(AdapterCase):
    def test_valid_checkpoint_report(self):
        rep = gc.verify_checkpoint_files(self.adapter, LAYERS, SHAPES,
                                         expected_revision="rev-test",
                                         expected_condition="multi", expected_seed=42)
        self.assertEqual(rep["tensor_count"], LAYERS * 4)
        self.assertEqual(rep["dtypes"], ["float32"])
        self.assertEqual(len(rep["adapter_sha256"]), 64)

    def test_mismatches_are_rejected(self):
        with self.assertRaisesRegex(gc.CheckpointError, "revision"):
            gc.verify_checkpoint_files(self.adapter, LAYERS, SHAPES, expected_revision="other")
        with self.assertRaisesRegex(gc.CheckpointError, "seed"):
            gc.verify_checkpoint_files(self.adapter, LAYERS, SHAPES, expected_seed=2026)
        with self.assertRaisesRegex(gc.CheckpointError, "expected"):
            gc.verify_checkpoint_files(self.adapter, LAYERS + 1, SHAPES)
        with self.assertRaisesRegex(gc.CheckpointError, "does not exist"):
            gc.verify_checkpoint_files(Path(self.tmp.name) / "nope", LAYERS, SHAPES)


class TestParameterOrdering(AdapterCase):
    def test_ordering_is_identical_and_matches_checkpoint_keys(self):
        names, shapes, offsets = gc.param_layout(self.named)
        self.assertEqual(names, [n for n, p in self.model.named_parameters() if p.requires_grad])
        self.assertEqual(len(names), LAYERS * 2 * 2)
        for n, s in zip(names, shapes):
            info = gc.parse_param(n)
            self.assertEqual(s, SHAPES[(info["module"], info["part"])])
        self.assertEqual(int(offsets[-1]), sum(int(np.prod(s)) for s in shapes))
        # an independently loaded copy has exactly the same layout
        other = gc.param_layout(gc.trainable_lora_params(load_adapter(self.adapter)))
        self.assertEqual(other[0], names)
        np.testing.assert_array_equal(other[2], offsets)
        # checkpoint keys map 1:1 (PEFT drops the adapter name when saving)
        from safetensors.torch import load_file
        saved = load_file(str(self.adapter / "adapter_model.safetensors"))
        self.assertEqual(sorted(n.replace(".default.", ".") for n in names), sorted(saved))

    def test_same_order_for_every_language(self):
        subs = subsets_for()
        grads, _, _ = gc.measure_subset(self.model, self.named, {l: subs[l][0] for l in gc.LANGS})
        sizes = {grads[l].shape for l in gc.LANGS}
        self.assertEqual(len(sizes), 1)
        names, _, offsets = gc.param_layout(self.named)
        # per-tensor slice of the flat vector equals that tensor's own gradient
        model, named = self.model, self.named
        g_flat, _ = gc.language_gradient(model, named, subs["hi"][0])
        np.testing.assert_array_equal(g_flat, grads["hi"])
        k = 3
        ex = subs["hi"][0]
        total = sum(e["n_pred"] for e in ex)
        for p in model.parameters():
            p.grad = None
        loss_sum = 0
        for e in ex:
            x = torch.tensor([e["ids"]])
            loss_sum = loss_sum + model(input_ids=x, labels=x).loss * e["n_pred"]
        (loss_sum / total).backward()
        direct = named[k][1].grad.detach().float().reshape(-1).numpy()
        np.testing.assert_allclose(g_flat[offsets[k]:offsets[k + 1]], direct, rtol=1e-4,
                                   atol=1e-7)


class TestTokenWeighting(AdapterCase):
    def test_matches_gradient_of_total_token_mean_loss(self):
        ex = synthetic_pool("bn", 6, seed=3)  # varied lengths 3..24
        g, info = gc.language_gradient(self.model, self.named, ex)
        total = sum(e["n_pred"] for e in ex)
        self.assertEqual(info["predicted_tokens"], total)
        for p in self.model.parameters():
            p.grad = None
        losses = []
        for e in ex:
            x = torch.tensor([e["ids"]])
            losses.append(self.model(input_ids=x, labels=x).loss * e["n_pred"])
        (torch.stack(losses).sum() / total).backward()
        direct = torch.cat([p.grad.reshape(-1) for _, p in self.named]).numpy()
        np.testing.assert_allclose(g, direct, rtol=1e-4, atol=1e-7)
        self.assertAlmostEqual(info["mean_nll_per_token"],
                               float(torch.stack(losses).sum().detach()) / total, places=4)
        # and it is NOT the unweighted mean over sentences
        per = []
        for e in ex:
            gi, _ = gc.language_gradient(self.model, self.named, [e])
            per.append(gi)
        self.assertFalse(np.allclose(g, np.mean(per, axis=0), rtol=1e-3))

    def test_eos_marker_is_not_a_prediction_target(self):
        ex = synthetic_pool("en", 1, seed=5)[0]
        x = torch.tensor([ex["ids"]])
        with torch.no_grad():
            out = self.model(input_ids=x, labels=x)
            logp = torch.log_softmax(out.logits[0].float(), dim=-1)
            targets = x[0, 1:]
            manual = -logp[:-1].gather(1, targets[:, None]).mean()
        self.assertAlmostEqual(float(out.loss), float(manual), places=5)
        self.assertEqual(ex["n_pred"], len(ex["ids"]) - 1)

    def test_gradients_cleared_between_languages(self):
        subs = subsets_for()
        a, _ = gc.language_gradient(self.model, self.named, subs["en"][0])
        gc.language_gradient(self.model, self.named, subs["hi"][0])
        b, _ = gc.language_gradient(self.model, self.named, subs["en"][0])
        np.testing.assert_array_equal(a, b)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))


class TestSubsets(unittest.TestCase):
    def test_deterministic_disjoint_exact(self):
        a, b = subsets_for(seed=42), subsets_for(seed=42)
        for lang in gc.LANGS:
            ids_a = [[i["example_id"] for i in s] for s in a[lang]]
            self.assertEqual(ids_a, [[i["example_id"] for i in s] for s in b[lang]])
            flat = [x for s in ids_a for x in s]
            self.assertEqual(len(flat), len(set(flat)))  # disjoint, no reuse
            for s in a[lang]:
                self.assertEqual(sum(i["n_pred"] for i in s), 48)
                for i in s:
                    self.assertEqual(len(i["ids"]) - 1, i["n_pred"])
        c = subsets_for(seed=7)
        self.assertNotEqual([i["example_id"] for i in a["en"][0]],
                            [i["example_id"] for i in c["en"][0]])

    def test_whole_sentence_policy_and_insufficient_pool(self):
        w = subsets_for(policy="whole")
        for lang in gc.LANGS:
            for s in w[lang]:
                self.assertGreaterEqual(sum(i["n_pred"] for i in s), 48)
                self.assertFalse(any(i["cut"] for i in s))
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            gc.build_subsets(synthetic_pool("en", 3, 0), 3, 500, 42, 0)

    def test_subset_record(self):
        s = subsets_for()["hi"][1]
        rec = gc.subset_record(s)
        self.assertEqual(rec["predicted_tokens"], 48)
        self.assertEqual(rec["example_ids"], [i["example_id"] for i in s])
        self.assertEqual(rec["cut_examples"], len(rec["cut_example_ids"]))


class TestWeightsUnchanged(AdapterCase):
    def test_measurement_leaves_weights_identical(self):
        before = gc.tensor_hash(self.named)
        frozen_before = gc.tensor_hash(gc.frozen_params(self.model))
        subs = subsets_for()
        for s in range(3):
            _, info, ref = gc.measure_subset(self.model, self.named,
                                             {l: subs[l][s] for l in gc.LANGS}, self.adapter)
            self.assertEqual(ref, before)
            self.assertTrue(all(info[l]["state_hash_after"] == before for l in gc.LANGS))
        self.assertEqual(gc.tensor_hash(self.named), before)
        self.assertEqual(gc.tensor_hash(gc.frozen_params(self.model)), frozen_before)
        gc.assert_model_matches_checkpoint(self.model, self.adapter)

    def test_weight_change_is_detected(self):
        target = self.named[0][1]  # layer-0 LoRA weight

        def mutate(*_):  # runs before layer 0 uses the weight, so autograd stays valid
            with torch.no_grad():
                target.add_(1e-3)

        handle = self.model.base_model.model.model.layers[0].register_forward_pre_hook(mutate)
        subs = subsets_for()
        with self.assertRaises(gc.StateChangedError):
            gc.measure_subset(self.model, self.named, {l: subs[l][0] for l in gc.LANGS},
                              self.adapter)
        handle.remove()
        with self.assertRaises(gc.StateChangedError):
            gc.assert_model_matches_checkpoint(self.model, self.adapter)


class TestCosine(unittest.TestCase):
    def test_known_values(self):
        e1, e2 = np.array([1, 0, 0], np.float32), np.array([0, 1, 0], np.float32)
        self.assertEqual(gc.pair_metrics(e1, e2)["cosine"], 0.0)
        m = gc.pair_metrics(e1, -3 * e1)
        self.assertAlmostEqual(m["cosine"], -1.0)
        self.assertTrue(m["negative_cosine"])
        self.assertAlmostEqual(m["dot"], -3.0)
        self.assertAlmostEqual(m["norm_ratio_a_over_b"], 1 / 3)
        m = gc.pair_metrics(2 * e2, 5 * e2)
        self.assertAlmostEqual(m["cosine"], 1.0)
        self.assertFalse(m["negative_cosine"])

    def test_matches_torch_and_handles_zero(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=1000).astype(np.float32), rng.normal(size=1000).astype(np.float32)
        ref = float(torch.nn.functional.cosine_similarity(torch.tensor(a, dtype=torch.float64),
                                                          torch.tensor(b, dtype=torch.float64),
                                                          dim=0))
        self.assertAlmostEqual(gc.pair_metrics(a, b)["cosine"], ref, places=10)
        z = gc.pair_metrics(np.zeros(1000, np.float32), b)
        self.assertTrue(math.isnan(z["cosine"]))
        self.assertIsNone(z["negative_cosine"])
        with self.assertRaises(ValueError):
            gc.pair_metrics(a, b[:10])

    def test_scope_slices_and_layer_metrics(self):
        names = [f"x.layers.{l}.self_attn.{m}.lora_{p}.default.weight"
                 for l in range(2) for m in ("q_proj", "v_proj") for p in ("A", "B")]
        sizes = [2] * len(names)
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        rng = np.random.default_rng(1)
        grads = {l: rng.normal(size=offsets[-1]).astype(np.float32) for l in gc.LANGS}
        rows, layer_rows = gc.subset_metrics(grads, names, offsets, 0)
        q0 = gc.scope_indices(names, offsets, lambda i: i["layer"] == 0 and i["module"] == "q_proj")
        np.testing.assert_array_equal(q0, [0, 1, 2, 3])
        r = [x for x in layer_rows if x["layer"] == 0 and x["module"] == "q_proj"
             and x["pair"] == "en_hi"][0]
        self.assertAlmostEqual(r["cosine"], gc.pair_metrics(grads["en"][q0], grads["hi"][q0])["cosine"])
        allrow = [x for x in rows if x["scope"] == "all" and x["pair"] == "hi_bn"][0]
        self.assertAlmostEqual(allrow["cosine"], gc.pair_metrics(grads["hi"], grads["bn"])["cosine"])
        agg = gc.aggregate_layer_rows(layer_rows * 1, 1)
        self.assertEqual(len(agg), 2 * 2 * 3)


class TestMissingGradients(AdapterCase):
    def test_unused_parameter_reported_and_zero(self):
        extra = torch.nn.Parameter(torch.ones(2, 3))
        named = self.named + [("extra.layers.0.self_attn.q_proj.lora_A.unused", extra)]
        ex = subsets_for()["en"][0]
        g, info = gc.language_gradient(self.model, named, ex)
        names, _, offsets = gc.param_layout(named)
        self.assertEqual(info["missing"], {named[-1][0]: len(ex)})
        self.assertFalse(np.any(g[offsets[-2]:offsets[-1]]))
        self.assertIn(named[-1][0], gc.zero_norm_tensors(g, names, offsets))
        m = gc.pair_metrics(g[offsets[-2]:offsets[-1]], g[offsets[-2]:offsets[-1]])
        self.assertTrue(math.isnan(m["cosine"]))

    def test_layer_aggregate_counts_undefined_cosines(self):
        rows = [{"subset": s, "layer": 0, "module": "q_proj", "pair": "en_hi",
                 "cosine": c, "dot": 0.0, "negative_cosine": n, "norm_ratio_a_over_b": 1.0,
                 "norm_en": 1.0, "norm_hi": 1.0, "norm_bn": 1.0}
                for s, (c, n) in enumerate([(-0.5, True), (float("nan"), None), (0.2, False)])]
        agg = gc.aggregate_layer_rows(rows, 3)[0]
        self.assertEqual(agg["undefined_cosine_subsets"], 1)
        self.assertAlmostEqual(agg["negative_cosine_fraction"], 0.5)
        self.assertAlmostEqual(agg["cosine_mean"], -0.15)


class TestOutputSafety(unittest.TestCase):
    def test_never_overwrites(self):
        import measure_gradients as mg
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "gradients"
            target.mkdir()
            (target / "existing.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                mg.open_staging(target)
            self.assertEqual((target / "existing.txt").read_text(), "keep")
            empty = Path(d) / "empty"
            empty.mkdir()
            staging = mg.open_staging(empty)
            (staging / "a.json").write_text("{}")
            mg.finalize(staging, empty)
            self.assertTrue((empty / "a.json").exists())
            with self.assertRaises(FileExistsError):
                mg.open_staging(empty)
        self.assertEqual(mg.output_status(ROOT / "results/phase5/multi"), "protected")


if __name__ == "__main__":
    unittest.main()
