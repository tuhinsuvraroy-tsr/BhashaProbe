"""LEGACY tests of the ORIGINAL Phase 4 implementation in src/analysis/.

The original Phase 4 code was superseded by scripts/phase4_repaired/ (tested in
tests/phase4_repaired/).  These tests are kept unchanged as a record of the
original implementation's known gaps and are excluded from the default run.
Run them explicitly with:  venv/bin/python -B -m pytest -m legacy
Known result (2026-12-07): test_phase4_numerics.py has 5 failures because the
original linear_cka() does not validate non-finite, degenerate or mismatched input.
"""
import pytest

pytestmark = pytest.mark.legacy

import unittest
import numpy as np

from analysis.compute_cka import linear_cka


class TestLinearCKA(unittest.TestCase):

    def test_self_similarity_is_one(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 64))

        score = linear_cka(x, x)

        self.assertAlmostEqual(
            score,
            1.0,
            places=6,
        )

    def test_scale_invariance(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(100, 64))

        score = linear_cka(x, 3.5 * x)

        self.assertAlmostEqual(
            score,
            1.0,
            places=6,
        )

    def test_result_is_in_valid_range(self):
        rng = np.random.default_rng(42)

        x = rng.normal(size=(100, 64))
        y = rng.normal(size=(100, 64))

        score = linear_cka(x, y)

        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()