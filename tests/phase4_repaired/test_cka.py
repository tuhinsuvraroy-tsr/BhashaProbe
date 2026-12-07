"""CKA tests: symmetry, self-similarity, invariances, numerical stability,
input validation, and exactness of the fast bootstrap/permutation code."""
import sys
import unittest

import numpy as np

from ._helpers import ROOT
import cka_lib as ck


def rand(seed, n=40, d=12):
    return np.random.default_rng(seed).normal(size=(n, d))


class TestLinearCKA(unittest.TestCase):
    def test_self_similarity_is_one(self):
        x = rand(0)
        self.assertAlmostEqual(ck.linear_cka(x, x), 1.0, places=12)
        self.assertAlmostEqual(ck.debiased_cka(x, x), 1.0, places=12)

    def test_symmetry(self):
        x, y = rand(1), rand(2, d=7)
        self.assertAlmostEqual(ck.linear_cka(x, y), ck.linear_cka(y, x), places=14)
        self.assertAlmostEqual(ck.debiased_cka(x, y), ck.debiased_cka(y, x), places=14)

    def test_range(self):
        for s in range(5):
            v = ck.linear_cka(rand(s), rand(s + 100))
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    def test_invariances(self):
        x, y = rand(3), rand(4)
        base = ck.linear_cka(x, y)
        q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(12, 12)))
        self.assertAlmostEqual(ck.linear_cka(x @ q, y), base, places=12)   # rotation
        self.assertAlmostEqual(ck.linear_cka(13 * x, -0.25 * y), base, places=12)  # scale
        self.assertAlmostEqual(ck.linear_cka(x + 1e3, y - 7), base, places=9)  # translation

    def test_numerical_stability(self):
        x, y = rand(6), rand(7)
        base = ck.linear_cka(x, y)
        # float32 inputs and very large magnitudes give the same answer
        self.assertAlmostEqual(ck.linear_cka(x.astype(np.float32), y.astype(np.float32)),
                               ck.linear_cka(x.astype(np.float32).astype(np.float64),
                                             y.astype(np.float32).astype(np.float64)), places=12)
        self.assertAlmostEqual(ck.linear_cka(x * 1e6, y * 1e-6), base, places=9)
        # massive-activation outlier dimension (as in Qwen hidden states) stays finite
        xo = x.copy(); xo[:, 0] *= 1e4
        v = ck.linear_cka(xo, y)
        self.assertTrue(np.isfinite(v) and 0 <= v <= 1)
        self.assertGreater(ck.top_variance_share(xo), 0.99)

    def test_matches_original_phase4_formula(self):
        sys.path.insert(0, str(ROOT / "src"))
        try:
            from analysis.compute_cka import linear_cka as original
        finally:
            sys.path.remove(str(ROOT / "src"))
        for s in range(3):
            x, y = rand(s, n=30, d=9), rand(s + 50, n=30, d=5)
            self.assertAlmostEqual(ck.linear_cka(x, y), original(x, y), places=12)

    def test_context_argument_is_accepted(self):
        x = rand(8)
        self.assertAlmostEqual(ck.linear_cka(x, x, context="en[layer=3] vs hi[layer=3]"), 1.0)
        bad = x.copy(); bad[2, 1] = np.nan
        with self.assertRaisesRegex(ValueError, r"non-finite.*layer=3"):
            ck.linear_cka(bad, x, context="layer=3")

    def test_input_validation(self):
        x = rand(9)
        for v in (np.nan, np.inf, -np.inf):
            bad = x.copy(); bad[0, 0] = v
            with self.assertRaisesRegex(ValueError, "non-finite"):
                ck.linear_cka(bad, x)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            ck.linear_cka(np.ones((10, 3)), rand(10, n=10))
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            ck.linear_cka(np.ones(4), np.ones((4, 1)))
        with self.assertRaisesRegex(ValueError, "same number of examples"):
            ck.linear_cka(np.ones((4, 2)), np.ones((3, 2)))

    def test_debiased_cka_near_zero_for_independent_data(self):
        biased, debiased = [], []
        for s in range(10):
            x, y = rand(s, n=200, d=30), rand(s + 1000, n=200, d=30)
            biased.append(ck.linear_cka(x, y))
            debiased.append(ck.debiased_cka(x, y))
        self.assertLess(abs(np.mean(debiased)), 0.02)
        self.assertGreater(np.mean(biased), np.mean(debiased) + 0.05)


class TestResampling(unittest.TestCase):
    def test_weighted_bootstrap_equals_explicit_resampling(self):
        rng = np.random.default_rng(0)
        x, y = rand(10, n=15, d=6), rand(11, n=15, d=4)
        k, l = ck.gram(x), ck.gram(y)
        groups = np.repeat(np.arange(5), 3)
        for g in (None, groups):
            w = ck.bootstrap_weights(15, 20, rng, g)
            fast = ck.bootstrap_cka(k, l, w)
            for b in range(w.shape[1]):
                idx = np.repeat(np.arange(15), w[:, b].astype(int))
                self.assertAlmostEqual(fast[b], ck.linear_cka(x[idx], y[idx]), places=10)

    def test_cluster_weights_respect_groups(self):
        groups = np.repeat(np.arange(4), [2, 3, 1, 4])
        w = ck.bootstrap_weights(10, 50, np.random.default_rng(1), groups)
        for g in range(4):
            cols = w[groups == g]
            self.assertTrue((cols == cols[0]).all())
        np.testing.assert_array_equal(
            np.array([w[groups == g][0] for g in range(4)]).sum(0), np.full(50, 4))

    def test_permutation_statistic_equals_explicit(self):
        x, y = rand(12, n=20, d=5), rand(13, n=20, d=6)
        kc, lc = ck.center_gram(ck.gram(x)), ck.center_gram(ck.gram(y))
        perm = np.random.default_rng(2).permutation(20)
        fast = ck.permuted_cka(kc, lc, ck.permutation_flat_index(perm))
        self.assertAlmostEqual(fast, ck.linear_cka(x, y[perm]), places=12)

    def test_permutation_pvalues(self):
        rng = np.random.default_rng(3)
        null = rng.normal(size=(999, 6))
        obs = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 10.0])
        p_raw, p_adj = ck.permutation_pvalues(obs, null)
        self.assertTrue(((p_raw >= 1 / 1000) & (p_raw <= 1)).all())
        self.assertTrue((p_adj >= p_raw).all())
        self.assertAlmostEqual(p_raw[-1], 1 / 1000)
        self.assertAlmostEqual(p_adj[-1], 1 / 1000)
        self.assertGreater(p_adj[0], 0.5)

    def test_aligned_representations_beat_permutation_null(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=(60, 5))
        x = z @ rng.normal(size=(5, 20)) + 0.5 * rng.normal(size=(60, 20))
        y = z @ rng.normal(size=(5, 15)) + 0.5 * rng.normal(size=(60, 15))
        kc, lc = ck.center_gram(ck.gram(x)), ck.center_gram(ck.gram(y))
        obs = ck.cka_from_centered(kc, lc)
        null = np.array([ck.permuted_cka(kc, lc, ck.permutation_flat_index(rng.permutation(60)))
                         for _ in range(199)])
        p_raw, _ = ck.permutation_pvalues(np.array([obs]), null[:, None])
        self.assertLess(p_raw[0], 0.01)


if __name__ == "__main__":
    unittest.main()
