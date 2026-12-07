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

import numpy as np
import torch
import unittest

from analysis.compute_cka import linear_cka
from analysis.extract_representations import assert_finite_tensor, mean_pool


class TestPhase4Numerics(unittest.TestCase):
    def test_cka_self_similarity_is_one(self):
        x = np.arange(24, dtype=np.float64).reshape(6, 4)
        self.assertAlmostEqual(linear_cka(x, x), 1.0)

    def test_cka_is_symmetric(self):
        rng = np.random.default_rng(7)
        x, y = rng.normal(size=(9, 5)), rng.normal(size=(9, 5))
        self.assertAlmostEqual(linear_cka(x, y), linear_cka(y, x))

    def test_cka_is_scale_invariant_and_in_range(self):
        rng = np.random.default_rng(9)
        x, y = rng.normal(size=(10, 4)), rng.normal(size=(10, 6))
        score = linear_cka(x, y)
        self.assertAlmostEqual(linear_cka(13 * x, -0.25 * y), score)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_cka_rejects_nonfinite_input(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                x = np.eye(4); x[0, 0] = bad
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    linear_cka(x, np.eye(4))

    def test_cka_rejects_constant_representation(self):
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            linear_cka(np.ones((4, 3)), np.eye(4))

    def test_cka_validates_shapes(self):
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            linear_cka(np.ones(4), np.ones((4, 1)))
        with self.assertRaisesRegex(ValueError, "same number"):
            linear_cka(np.ones((4, 2)), np.ones((3, 2)))

    def test_attention_mask_mean_pooling_excludes_padding(self):
        hidden = torch.tensor([[[1.0, 3.0], [5.0, 7.0], [999.0, 999.0]]])
        pooled = mean_pool(hidden, torch.tensor([[1, 1, 0]]))
        self.assertTrue(torch.equal(pooled, torch.tensor([[3.0, 5.0]])))

    def test_attention_mask_pooling_accumulates_in_float32(self):
        # Finite FP16 values whose FP16 sum would overflow must remain valid.
        hidden = torch.tensor([[[40000.0], [40000.0]]], dtype=torch.float16)
        pooled = mean_pool(hidden, torch.tensor([[1, 1]]))
        self.assertEqual(pooled.dtype, torch.float32)
        self.assertEqual(pooled.item(), 40000.0)

    def test_attention_mask_mean_pooling_rejects_all_padding(self):
        with self.assertRaisesRegex(ValueError, "all-padding"):
            mean_pool(torch.ones((1, 2, 3)), torch.zeros((1, 2), dtype=torch.long))

    def test_representation_validation_reports_context(self):
        x = torch.ones((1, 2, 3)); x[0, 1, 2] = float("inf")
        with self.assertRaisesRegex(FloatingPointError, r"language=bn.*example_index=58.*layer_index=35"):
            assert_finite_tensor(x, language="bn", example_index=58, layer_index=35, stage="hidden")
