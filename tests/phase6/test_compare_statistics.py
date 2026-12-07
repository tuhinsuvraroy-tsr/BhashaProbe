"""Phase 6C comparison statistics (synthetic data; no model weights)."""
import copy
import math
import unittest

import numpy as np

from ._helpers import ROOT  # noqa: F401  (puts scripts/phase6 and phase4_repaired on sys.path)
import evaluate_pcgrad as ep


def rows(nll, nbytes, texts=None):
    texts = texts or [f"s{i}" for i in range(len(nll))]
    return [{"text": t, "nll_nats": float(a), "utf8_bytes": int(b),
             "predicted_tokens": 3, "bpb": a / (math.log(2) * b)}
            for t, a, b in zip(texts, nll, nbytes)]


class TestPairedStats(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = 60
        self.bytes = rng.integers(20, 200, self.n)
        self.nll_c = rng.uniform(10, 100, self.n)
        self.nll_p = self.nll_c * 0.99
        self.groups = np.repeat(np.arange(15), 4)

    def test_corpus_and_per_sentence_deltas(self):
        w = ep.cluster_weights(self.groups, 200, 1)
        s = ep.paired_stats(rows(self.nll_c, self.bytes), rows(self.nll_p, self.bytes), w)
        corpus = (self.nll_c.sum() - self.nll_p.sum()) / (math.log(2) * self.bytes.sum())
        per = np.mean((self.nll_c - self.nll_p) / (math.log(2) * self.bytes))
        self.assertAlmostEqual(s["corpus_bpb_delta_control_minus_pcgrad"], corpus, places=12)
        self.assertAlmostEqual(s["mean_per_sentence_delta"], per, places=12)
        self.assertEqual(s["fraction_sentences_pcgrad_better"], 1.0)
        lo, hi = s["corpus_delta_ci95"]
        self.assertLess(lo, hi)

    def test_identical_models_give_zero_delta(self):
        w = ep.cluster_weights(self.groups, 100, 1)
        s = ep.paired_stats(rows(self.nll_c, self.bytes), rows(self.nll_c, self.bytes), w)
        self.assertEqual(s["corpus_bpb_delta_control_minus_pcgrad"], 0.0)
        self.assertEqual(s["corpus_delta_ci95"], [0.0, 0.0])

    def test_misaligned_files_are_rejected(self):
        w = ep.cluster_weights(self.groups, 10, 1)
        texts = [f"s{i}" for i in range(self.n)]
        shuffled = texts[1:] + texts[:1]
        with self.assertRaises(ValueError):
            ep.paired_stats(rows(self.nll_c, self.bytes, texts),
                            rows(self.nll_p, self.bytes, shuffled), w)


class TestClusterBootstrap(unittest.TestCase):
    def test_whole_documents_are_resampled(self):
        groups = np.repeat(np.arange(10), [1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        w = ep.cluster_weights(groups, 300, 3)
        self.assertEqual(w.shape, (len(groups), 300))
        for g in np.unique(groups):
            block = w[groups == g]
            self.assertTrue((block == block[0]).all())
        # Expected multiplicity of every row is 1.
        self.assertTrue(np.allclose(w.mean(axis=1), 1.0, atol=0.25))

    def test_reproducible_from_seed(self):
        groups = np.repeat(np.arange(5), 2)
        np.testing.assert_array_equal(ep.cluster_weights(groups, 20, 9), ep.cluster_weights(groups, 20, 9))


class TestFairnessAndDescribe(unittest.TestCase):
    def meta(self):
        return {"seed": 42, "method": "control", "update_plan_sha256": "p", "data_sha256": {"a": "1"},
                "model_revision": "r", "model_dtype": "fp16", "pcgrad_source_sha256": "s",
                "config": {"lr": 2e-4, "method": "control"},
                "training_stats": {"initial_lora_sha256": "i", "optimizer_steps": 95,
                                   "tokens_by_language": {"en": 1}}}

    def test_identical_runs_are_fair(self):
        c = self.meta(); p = copy.deepcopy(c); p["method"] = p["config"]["method"] = "pcgrad"
        self.assertTrue(ep.fairness_report(c, p)["all_match"])

    def test_any_difference_is_reported(self):
        for path in (("update_plan_sha256",), ("training_stats", "initial_lora_sha256"),
                     ("config", "lr"), ("training_stats", "optimizer_steps")):
            c = self.meta(); p = copy.deepcopy(c)
            tgt = p
            for k in path[:-1]:
                tgt = tgt[k]
            tgt[path[-1]] = "changed"
            rep = ep.fairness_report(c, p)
            self.assertFalse(rep["all_match"])
            self.assertTrue(rep["mismatches"])

    def test_describe_counts_signs(self):
        d = ep.describe([0.1, -0.2, 0.3])
        self.assertEqual((d["n_positive"], d["n_negative"]), (2, 1))
        self.assertAlmostEqual(d["sd"], float(np.std([0.1, -0.2, 0.3], ddof=1)))


if __name__ == "__main__":
    unittest.main()
