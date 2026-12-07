"""Adapter loading for representation extraction (tiny random Qwen3, CPU only).

These are software tests on synthetic weights; they do not validate any real
representation result."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ._helpers import EOS, tiny_model
import extract_representations as er
from p4r_common import phase5_lora_config


def save_adapter(directory, seed=0, zero_b=False, meta=None):
    from peft import get_peft_model

    model = get_peft_model(tiny_model(seed), phase5_lora_config())
    g = torch.Generator().manual_seed(seed + 7)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n and not zero_b:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    model.save_pretrained(directory)
    if meta is not None:
        (Path(directory) / "run_metadata.json").write_text(json.dumps(meta))
    return Path(directory)


def pooled(model, ids):
    x = torch.tensor([ids])
    with torch.inference_mode():
        out = model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True,
                    use_cache=False, return_dict=True)
    return er.pool_hidden_states(out.hidden_states, include_marker=False)


class TestAdapterProvenance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = save_adapter(Path(self.tmp.name) / "a", meta={
            "condition": "hi", "seed": 123, "model_revision": er.MODEL_REVISION,
            "tokens_consumed": 999})

    def tearDown(self):
        self.tmp.cleanup()

    def test_records_hash_condition_and_seed(self):
        prov = er.adapter_provenance(self.dir, "hi", 123, expected_base=None)
        self.assertEqual(prov["condition"], "hi")
        self.assertEqual(prov["seed"], 123)
        self.assertEqual(prov["adapter_model_sha256"],
                         er.sha256_file(self.dir / "adapter_model.safetensors"))
        self.assertEqual(prov["training_metadata"]["tokens_consumed"], 999)

    def test_condition_or_seed_mismatch_fails(self):
        with self.assertRaises(er.AdapterError):
            er.adapter_provenance(self.dir, "bn", 123, expected_base=None)
        with self.assertRaises(er.AdapterError):
            er.adapter_provenance(self.dir, "hi", 42, expected_base=None)

    def test_wrong_base_model_fails(self):
        with self.assertRaises(er.AdapterError):
            er.adapter_provenance(self.dir, "hi", 123, expected_base="some/other-model")

    def test_missing_weights_fail_clearly(self):
        (self.dir / "adapter_model.safetensors").unlink()
        with self.assertRaisesRegex(er.AdapterError, "missing"):
            er.adapter_provenance(self.dir, expected_base=None)

    def test_wrong_lora_config_fails(self):
        cfg_path = self.dir / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["r"] = 4
        cfg_path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(er.AdapterError, "r=4"):
            er.adapter_provenance(self.dir, expected_base=None)


class TestAdapterLoading(unittest.TestCase):
    def test_loads_exactly_and_changes_representations(self):
        with tempfile.TemporaryDirectory() as d:
            adir = save_adapter(Path(d) / "a", seed=0)
            ids = [EOS, 7, 9, 11, 13, 15]
            base_rep = pooled(tiny_model(0), ids)
            model, check = er.load_adapter_verified(tiny_model(0), adir)
            self.assertEqual(check["max_abs_diff_vs_file"], 0.0)
            self.assertEqual(check["tensors_loaded"], 2 * 2 * 2)  # layers x {q,v} x {A,B}
            ad_rep = pooled(model, ids)
            self.assertEqual(ad_rep.shape, base_rep.shape)
            self.assertTrue(np.isfinite(ad_rep).all())
            self.assertGreater(float(np.abs(ad_rep - base_rep).max()), 1e-6)
            # Embedding output (index 0) is untouched by q/v LoRA.
            np.testing.assert_array_equal(ad_rep[0], base_rep[0])
            # Equals the explicitly merged model.
            merged = model.merge_and_unload()
            np.testing.assert_allclose(pooled(merged, ids), ad_rep, atol=1e-5)

    def test_untrained_adapter_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            adir = save_adapter(Path(d) / "a", zero_b=True)
            with self.assertRaisesRegex(er.AdapterError, "untrained"):
                er.load_adapter_verified(tiny_model(0), adir)

    def test_tampered_weights_are_detected(self):
        from safetensors.torch import load_file, save_file
        with tempfile.TemporaryDirectory() as d:
            adir = save_adapter(Path(d) / "a")
            f = adir / "adapter_model.safetensors"
            t = load_file(str(f))
            t["extra.lora_A.weight"] = torch.zeros(2, 2)
            save_file(t, str(f))
            with self.assertRaises(er.AdapterError):
                er.load_adapter_verified(tiny_model(0), adir)


class TestCommandLine(unittest.TestCase):
    def test_base_defaults_unchanged(self):
        args = er.parse_args([])
        self.assertIsNone(args.adapter_dir)
        self.assertEqual(args.max_length, 512)
        self.assertFalse(args.include_marker)

    def test_adapter_requires_name(self):
        with self.assertRaises(SystemExit):
            er.parse_args(["--adapter-dir", "x"])

    def test_condition_without_adapter_is_rejected(self):
        with self.assertRaises(SystemExit):
            er.parse_args(["--condition", "en"])


if __name__ == "__main__":
    unittest.main()
