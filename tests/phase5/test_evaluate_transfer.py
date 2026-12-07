"""Phase 5 evaluator safety, provenance and metric tests (no model weights).

Scoring itself needs the real model and is not exercised here; these tests
check alignment, provenance recording, refusal behaviour and the BPB formulas.
"""
import ast
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "scripts" / "phase5" / "evaluate_transfer.py"
spec = importlib.util.spec_from_file_location("phase5_evaluate_transfer_under_test", PATH)
et = importlib.util.module_from_spec(spec)
spec.loader.exec_module(et)


def fake_scorer(text):
    n = max(1, len(text) // 2)
    nll = 0.5 * n + 0.01 * len(text)
    nbytes = len(text.encode("utf-8"))
    return {"nll_nats": nll, "predicted_tokens": n, "utf8_bytes": nbytes,
            "bpb": nll / (math.log(2) * nbytes)}


def rows(texts, with_ids=True):
    return [({"text": t, "source_id": str(i + 1)} if with_ids else {"text": t})
            for i, t in enumerate(texts)]


TEXTS = ["alpha beta", "गामा डेल्टा", "এপসিলন", "zeta eta theta"]


class TestScoreFunctionUnchanged(unittest.TestCase):
    def test_score_source_identical_to_phase5_version(self):
        src = PATH.read_text(encoding="utf-8")
        node = next(n for n in ast.parse(src).body
                    if isinstance(n, ast.FunctionDef) and n.name == "score")
        digest = hashlib.sha256(ast.get_source_segment(src, node).encode()).hexdigest()
        self.assertEqual(digest, et.SCORE_SOURCE_SHA256)


class TestAlignment(unittest.TestCase):
    def test_records_position_and_id_in_order(self):
        scored = et.score_rows(rows(TEXTS), fake_scorer, "en", expected_n=4)
        self.assertEqual([s["position"] for s in scored], [0, 1, 2, 3])
        self.assertEqual([s["example_id"] for s in scored], ["1", "2", "3", "4"])
        self.assertEqual([s["text"] for s in scored], TEXTS)

    def test_unscorable_example_raises_instead_of_skipping(self):
        def scorer(text):
            return None if text == TEXTS[2] else fake_scorer(text)
        with self.assertRaisesRegex(et.EvaluationIntegrityError, "unscorable"):
            et.score_rows(rows(TEXTS), scorer, "hi")

    def test_missing_examples_fail_count_check(self):
        with self.assertRaisesRegex(et.EvaluationIntegrityError, "expected 5"):
            et.score_rows(rows(TEXTS), fake_scorer, "bn", expected_n=5)

    def test_duplicate_example_ids_fail(self):
        r = rows(TEXTS)
        r[3]["source_id"] = "2"
        with self.assertRaisesRegex(et.EvaluationIntegrityError, "duplicate"):
            et.score_rows(r, fake_scorer, "en")

    def test_rows_without_ids_use_positions(self):
        scored = et.score_rows(rows(TEXTS, with_ids=False), fake_scorer, "en")
        self.assertEqual(scored[0]["example_id"], "pos0")

    def test_base_alignment_detects_reordering_and_missing_rows(self):
        scored = et.score_rows(rows(TEXTS), fake_scorer, "en")
        base = [{"text": t, **fake_scorer(t)} for t in TEXTS]
        self.assertEqual(len(et.align_with_base(scored, base, "en")), 4)
        swapped = [base[1], base[0]] + base[2:]
        with self.assertRaisesRegex(et.EvaluationIntegrityError, "mismatch at position 0"):
            et.align_with_base(scored, swapped, "en")
        with self.assertRaisesRegex(et.EvaluationIntegrityError, "base has 3"):
            et.align_with_base(scored, base[:3], "en")

    def test_zip_strict_rejects_length_mismatch(self):
        with self.assertRaises(et.EvaluationIntegrityError):
            list(et.zip_strict([1, 2], [1]))


class TestMetrics(unittest.TestCase):
    def test_corpus_bpb_is_ratio_of_sums(self):
        scored = et.score_rows(rows(TEXTS), fake_scorer, "en")
        s = et.corpus_summary(scored)
        nll = sum(fake_scorer(t)["nll_nats"] for t in TEXTS)
        nbytes = sum(len(t.encode()) for t in TEXTS)
        self.assertAlmostEqual(s["bits_per_byte"], nll / (math.log(2) * nbytes), places=12)
        mean_of_ratios = sum(fake_scorer(t)["bpb"] for t in TEXTS) / len(TEXTS)
        self.assertNotAlmostEqual(s["bits_per_byte"], mean_of_ratios, places=6)

    def test_paired_comparison_reports_both_estimands(self):
        scored = et.score_rows(rows(TEXTS), fake_scorer, "en")
        base = [{"text": t, **{k: (v * 1.2 if k in ("nll_nats", "bpb") else v)
                               for k, v in fake_scorer(t).items()}} for t in TEXTS]
        c = et.base_comparison(et.align_with_base(scored, base, "en"), seed=1)
        corpus = et.corpus_summary(scored)["bits_per_byte"]
        self.assertAlmostEqual(c["corpus_bpb_improvement_vs_base"], 0.2 * corpus, places=12)
        per = sum(0.2 * fake_scorer(t)["bpb"] for t in TEXTS) / len(TEXTS)
        self.assertAlmostEqual(c["bpb_improvement_vs_base"], per, places=12)
        self.assertEqual(c["positive_fraction"], 1.0)
        lo, hi = c["paired_bootstrap_95ci"]
        self.assertLessEqual(lo, hi)


class TestProvenanceAndOutputSafety(unittest.TestCase):
    def make_adapter(self, d, meta):
        d = Path(d)
        (d / "adapter_model.safetensors").write_bytes(b"weights")
        (d / "adapter_config.json").write_text(json.dumps(
            {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ["q_proj", "v_proj"],
             "base_model_name_or_path": "Qwen/Qwen3-4B"}))
        (d / "run_metadata.json").write_text(json.dumps(meta))
        return d

    def test_adapter_hash_and_metadata_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            a = self.make_adapter(d, {"condition": "en", "seed": 42, "tokens_consumed": 200039,
                                      "model_revision": et.MODEL_REVISION})
            prov = et.adapter_provenance(a, "en", 42, et.MODEL_REVISION)
            self.assertEqual(prov["adapter_model_sha256"], hashlib.sha256(b"weights").hexdigest())
            self.assertEqual(prov["training_metadata"]["tokens_consumed"], 200039)
            self.assertEqual(prov["adapter_dir"], str(Path(d).resolve()))

    def test_adapter_metadata_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as d:
            a = self.make_adapter(d, {"condition": "en", "seed": 42,
                                      "model_revision": et.MODEL_REVISION})
            with self.assertRaisesRegex(et.EvaluationIntegrityError, "seed"):
                et.adapter_provenance(a, "en", 123, et.MODEL_REVISION)
            with self.assertRaisesRegex(et.EvaluationIntegrityError, "condition"):
                et.adapter_provenance(a, "hi", 42, et.MODEL_REVISION)
            with self.assertRaisesRegex(et.EvaluationIntegrityError, "model_revision"):
                et.adapter_provenance(a, "en", 42, "other-revision")

    def test_missing_adapter_weights_fail(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(et.EvaluationIntegrityError):
                et.adapter_provenance(d, "en", 42, et.MODEL_REVISION)

    def test_existing_outputs_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            outs = et.planned_outputs(d, "en_seed42_final")
            outs[1].write_text("previous result")
            with self.assertRaises(FileExistsError):
                et.refuse_existing(outs)
            with self.assertRaises(FileExistsError):
                et.write_outputs_atomically({outs[1]: "new"})
            self.assertEqual(outs[1].read_text(), "previous result")

    def test_atomic_write_leaves_no_partial_files(self):
        with tempfile.TemporaryDirectory() as d:
            outs = et.planned_outputs(d, "x")
            et.write_outputs_atomically({p: "ok" for p in outs})
            self.assertTrue(all(p.read_text() == "ok" for p in outs))
            self.assertEqual(list(Path(d).glob("*.partial")), [])

    def test_cli_refuses_existing_output_before_loading_model(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "base_summary.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                et.main(["--condition", "base", "--output-dir", d, "--dry-run"])

    def test_cli_requires_adapter_for_non_base(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                et.main(["--condition", "en", "--output-dir", d, "--dry-run"])


if __name__ == "__main__":
    unittest.main()
