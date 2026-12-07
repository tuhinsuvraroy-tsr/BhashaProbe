"""Phase 7 infrastructure tests (synthetic data; no model weights, no training)."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

from ._helpers import ROOT, fake_adapter, make_rep_dir
import p7_common as pc
import p7_stats as st
import build_control_data as bcd
import compute_phase7_cka as p7cka
import run_phase7_training as rpt
import transfer_decomposition as td


def rows(nll, nbytes, texts):
    return [{"text": t, "nll_nats": float(a), "utf8_bytes": int(b), "predicted_tokens": 2}
            for a, b, t in zip(nll, nbytes, texts)]


class TestStats(unittest.TestCase):
    def test_corpus_bpb(self):
        r = rows([10, 30], [8, 24], ["a", "b"])
        self.assertAlmostEqual(st.corpus_bpb(r), 40 / (math.log(2) * 32))

    def test_validation_catches_problems(self):
        texts = ["ab", "cd"]
        good = rows([1, 2], [2, 2], texts)
        st.validate_eval_rows(good, texts, "x")
        with self.assertRaises(st.EvalValidationError):
            st.validate_eval_rows(good[:1], texts, "x")
        with self.assertRaises(st.EvalValidationError):
            st.validate_eval_rows(list(reversed(good)), texts, "x")
        bad = rows([1, float("nan")], [2, 2], texts)
        with self.assertRaises(st.EvalValidationError):
            st.validate_eval_rows(bad, texts, "x")
        with self.assertRaises(st.EvalValidationError):
            st.validate_eval_rows(rows([1, 2], [2, 3], texts), texts, "x")

    def test_seed_stats_matches_scipy(self):
        v = [0.3, 0.5, 0.2, 0.4, 0.45]
        s = st.seed_stats(v)
        t = stats.ttest_1samp(v, 0.0)
        self.assertAlmostEqual(s["t"], t.statistic, places=10)
        self.assertAlmostEqual(s["p_two_sided"], t.pvalue, places=10)
        self.assertLess(s["ci95_low"], s["mean"])

    def test_holm(self):
        adj = st.holm([0.01, 0.04, None, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[3], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertIsNone(adj[2])

    def test_decompose_paired_and_unpaired(self):
        d = st.decompose({1: 0.5, 2: 0.6, 3: 0.55}, {1: 0.4, 2: 0.45, 3: 0.5})
        self.assertEqual(d["pairing"], "paired by seed")
        self.assertAlmostEqual(d["mean"], np.mean([0.1, 0.15, 0.05]))
        u = st.decompose({1: 0.5, 2: 0.6}, {7: 0.4, 8: 0.45, 9: 0.5})
        self.assertEqual(u["pairing"], "unpaired (seed sets differ)")
        self.assertAlmostEqual(u["mean"], 0.55 - 0.45)

    def test_document_bootstrap(self):
        texts = [f"s{i}" for i in range(20)]
        a = rows(np.linspace(5, 10, 20), [10] * 20, texts)
        self.assertEqual(st.document_bootstrap_delta(a, a, np.repeat(range(5), 4), 50), [0.0, 0.0])
        b = rows(np.linspace(5, 10, 20) * 0.9, [10] * 20, texts)
        lo, hi = st.document_bootstrap_delta(a, b, np.repeat(range(5), 4), 200)
        self.assertGreater(lo, 0)


class TestAdapterResolution(unittest.TestCase):
    def test_final_and_midrun_selected_by_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_adapter(root / "en/seed_42/final_20005_tokens", "en", 42, 20000, 20005, 256)
            fake_adapter(root / "en/seed_42/final_200039_tokens", "en", 42, 200000, 200039)
            fake_adapter(root / "en/seed_42/checkpoint_66667_tokens", "en", 42, 200000, 66667)
            fake_adapter(root / "en/seed_42/checkpoint_6684_tokens", "en", 42, 20000, 6684, 256)
            self.assertEqual(pc.resolve_adapter("en", 42, "final", root=root)["path"].name, "final_200039_tokens")
            self.assertEqual(pc.resolve_adapter("en", 42, "midrun", root=root)["path"].name, "checkpoint_66667_tokens")

    def test_ambiguity_and_absence_raise(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_adapter(root / "hi/seed_1/a_tokens", "hi", 1, 200000, 200006)
            fake_adapter(root / "hi/seed_1/b_tokens", "hi", 1, 200000, 200100)
            with self.assertRaises(pc.ResolutionError):
                pc.resolve_adapter("hi", 1, root=root)
            with self.assertRaises(pc.ResolutionError):
                pc.resolve_adapter("bn", 1, root=root)

    def test_misnamed_directory_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_adapter(root / "en/seed_42/final_200000_tokens", "en", 42, 20000, 20005)
            with self.assertRaises(pc.ResolutionError):
                pc.resolve_adapter("en", 42, root=root)


class TestControlData(unittest.TestCase):
    def test_shuffle_is_deterministic_permutation(self):
        t = "the quick brown fox jumps over the lazy dog"
        a, b = bcd.shuffle_words(t, "k", 1), bcd.shuffle_words(t, "k", 1)
        self.assertEqual(a, b)
        self.assertNotEqual(a, t)
        self.assertEqual(sorted(a.split()), sorted(t.split()))
        self.assertEqual(bcd.shuffle_words("single", "k", 1), "single")

    def test_build_writes_manifest_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            for split in ("train", "validation"):
                (src / split).mkdir(parents=True)
                for lang in pc.LANGS:
                    with open(src / split / f"{lang}.jsonl", "w") as f:
                        for i in range(5):
                            f.write(json.dumps({"text": f"w{i} x y z {lang}", "source_id": f"{lang}{i}"}) + "\n")
            out = Path(d) / "out"
            m = bcd.build(out, 3, src=src)
            self.assertEqual(m["stats"]["hi"]["sentences"], 5)
            self.assertTrue((out / "MANIFEST.json").is_file())
            self.assertEqual((out / "validation/en.jsonl").read_text(), (src / "validation/en.jsonl").read_text())
            with self.assertRaises(FileExistsError):
                bcd.build(out, 3, src=src)


class TestPhase7CKA(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        self.n, self.L, self.d = 24, 3, 6
        self.docs = [f"doc{i // 3}" for i in range(self.n)]
        shared = rng.normal(size=(self.n, self.L, self.d))
        self.base = {l: shared + 0.3 * rng.normal(size=shared.shape) for l in pc.LANGS}
        root = Path(self.tmp.name)
        self.base_dir = make_rep_dir(root / "base", self.base, self.docs)
        make_rep_dir(root / "reps/hi/seed_1", {l: v + 0.1 * rng.normal(size=v.shape) for l, v in self.base.items()},
                     self.docs, adapter={"adapter_dir": "x", "adapter_model_sha256": "h"})
        make_rep_dir(root / "reps/hi/seed_2", self.base, self.docs, adapter={"adapter_dir": "y"})
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_end_to_end_outputs_and_identity(self):
        out = self.root / "out"
        p7cka.main(["--base-dir", str(self.base_dir), "--rep-root", str(self.root / "reps"),
                    "--output-dir", str(out), "--n-boot", "50"])
        import csv
        same = list(csv.DictReader(open(out / "base_vs_adapter_cka.csv")))
        ident = [float(r["linear_cka_base_vs_adapter"]) for r in same if r["seed"] == "2"]
        self.assertTrue(all(abs(v - 1.0) < 1e-9 for v in ident))
        change = list(csv.DictReader(open(out / "cross_language_cka_change.csv")))
        self.assertTrue(all(abs(float(r["change"])) < 1e-12 for r in change if r["seed"] == "2"))
        summ = json.loads((out / "summary.json").read_text())
        self.assertAlmostEqual(summ["max_sanity"]["self_cka_min"], 1.0, places=9)
        self.assertLess(summ["max_sanity"]["symmetry_abs_diff_max"], 1e-12)
        self.assertTrue((out / "cka_change_by_layer.png").is_file())
        with self.assertRaises(FileExistsError):
            p7cka.main(["--base-dir", str(self.base_dir), "--rep-root", str(self.root / "reps"),
                        "--output-dir", str(out), "--n-boot", "5"])

    def test_misaligned_sentences_are_rejected(self):
        make_rep_dir(self.root / "reps/bn/seed_1", self.base, list(reversed(self.docs)))
        with self.assertRaises(p7cka.AlignmentError):
            p7cka.main(["--base-dir", str(self.base_dir), "--rep-root", str(self.root / "reps"),
                        "--output-dir", str(self.root / "o2"), "--dry-run"])

    def test_exclude_dims_removes_outlier_channel(self):
        """An injected high-variance dimension dominates CKA; excluding it restores the clean value."""
        import cka_lib as ck
        rng = np.random.default_rng(1)
        clean = {l: v.copy() for l, v in self.base.items()}
        spiked = {l: v.copy() for l, v in self.base.items()}
        # dimension 2 of EN gets a huge, sentence-specific spike unrelated to the other languages
        spiked["en"][:3, :, 2] += 500.0 * rng.normal(size=(3, self.L))
        base_dir = make_rep_dir(self.root / "spiked_base", spiked, self.docs)
        make_rep_dir(self.root / "reps_s/hi/seed_1", spiked, self.docs, adapter={"adapter_dir": "z"})
        keep = p7cka.keep_mask(self.d, [2])
        for layer in range(self.L):
            with_spike = ck.linear_cka(spiked["en"][:, layer].astype(np.float32), spiked["hi"][:, layer].astype(np.float32))
            excl = ck.linear_cka(spiked["en"][:, layer, keep].astype(np.float32), spiked["hi"][:, layer, keep].astype(np.float32))
            ref = ck.linear_cka(clean["en"][:, layer, keep].astype(np.float32), clean["hi"][:, layer, keep].astype(np.float32))
            self.assertLess(with_spike, 0.5 * ref)
            self.assertAlmostEqual(excl, ref, places=6)
        out = self.root / "excl"
        p7cka.main(["--base-dir", str(base_dir), "--rep-root", str(self.root / "reps_s"),
                    "--output-dir", str(out), "--n-boot", "20", "--exclude-dims", "2"])
        summ = json.loads((out / "summary.json").read_text())
        self.assertEqual(summ["excluded_hidden_dims"], [2])
        self.assertEqual(summ["n_dims_used"], self.d - 1)
        import csv
        change = list(csv.DictReader(open(out / "cross_language_cka_change.csv")))
        for r in change:
            layer = int(r["hidden_state"])
            a, b = r["pair"].split("_")
            expected = ck.linear_cka(spiked[a][:, layer, keep].astype(np.float32), spiked[b][:, layer, keep].astype(np.float32))
            self.assertAlmostEqual(float(r["base_cka"]), expected, places=9)

    def test_exclude_dims_validation(self):
        self.assertIsNone(p7cka.keep_mask(6, []))
        with self.assertRaises(ValueError):
            p7cka.keep_mask(6, [6])
        with self.assertRaises(SystemExit):
            p7cka.main(["--base-dir", str(self.base_dir), "--rep-root", str(self.root / "reps"),
                        "--exclude-dims", "1", "--within", "--dry-run"])


class TestScheduleMatchedComparison(unittest.TestCase):
    def test_signs_and_identity(self):
        import compare_schedule_matched as csm
        texts = [f"s{i}" for i in range(12)]
        docs = [f"d{i // 3}" for i in range(12)]
        nbytes = np.full(12, 100)
        base = rows(np.full(12, 100.0), nbytes, texts)
        b_run = rows(np.full(12, 80.0), nbytes, texts)     # better than base
        mid = rows(np.full(12, 85.0), nbytes, texts)       # worse than the B run
        multi = rows(np.full(12, 78.0), nbytes, texts)     # better than the B run
        r = csm.compare_rows(base, b_run, mid, multi, docs, n_boot=50)
        to_bpb = 1 / (math.log(2) * 100)
        self.assertAlmostEqual(r["gain_vs_base"], 20 * to_bpb, places=12)
        self.assertAlmostEqual(r["minus_phase5_midrun"], 5 * to_bpb, places=12)
        self.assertAlmostEqual(r["multi_minus_b"], 2 * to_bpb, places=12)
        same = csm.compare_rows(base, base, base, base, docs, n_boot=20)
        self.assertEqual(same["gain_vs_base"], 0.0)
        self.assertEqual(tuple(same["multi_minus_b_ci95"]), (0.0, 0.0))
        with self.assertRaises(st.EvalValidationError):
            csm.compare_rows(base, list(reversed(b_run)), None, None, docs, n_boot=5)


class TestOutlierDimensions(unittest.TestCase):
    def test_flags_only_high_variance_dimension(self):
        import outlier_dimensions as od
        rng = np.random.default_rng(2)
        n, L, d = 40, 2, 50
        reps = {l: rng.normal(size=(n, L, d)) for l in pc.LANGS}
        reps["en"][:4, 1, 7] += 60.0       # concentrated in 4 sentences, layer 1 only
        flagged = od.flag_dimensions(reps, threshold=0.05)
        self.assertEqual(sorted(flagged), [7])
        occ = flagged[7]
        self.assertEqual([(o["language"], o["hidden_state"]) for o in occ], [("en", 1)])
        c = reps["en"][:, 1, 7] - reps["en"][:, 1, 7].mean()
        expected = np.sort(c ** 2)[::-1][:5].sum() / (c ** 2).sum()
        self.assertAlmostEqual(occ[0]["top5_sentence_share_of_dim_variance"], expected, places=12)
        self.assertGreater(expected, 0.85)
        self.assertEqual(sorted(occ[0]["top5_positions"][:4]), [0, 1, 2, 3])
        shares = od.variance_shares(reps["hi"][:, 0, :])
        self.assertAlmostEqual(float(shares.sum()), 1.0, places=12)

    def test_refuses_adapter_representations_and_overwrite(self):
        import outlier_dimensions as od
        rng = np.random.default_rng(3)
        reps = {l: rng.normal(size=(6, 2, 4)) for l in pc.LANGS}
        with tempfile.TemporaryDirectory() as t:
            ad = make_rep_dir(Path(t) / "ad", reps, [f"d{i}" for i in range(6)], adapter={"adapter_dir": "x"})
            with self.assertRaises(SystemExit):
                od.main(["--rep-dir", str(ad), "--out", str(Path(t) / "o.json")])
            base = make_rep_dir(Path(t) / "base", reps, [f"d{i}" for i in range(6)])
            od.main(["--rep-dir", str(base), "--out", str(Path(t) / "o.json")])
            with self.assertRaises(FileExistsError):
                od.main(["--rep-dir", str(base), "--out", str(Path(t) / "o.json")])


class TestTransferDecomposition(unittest.TestCase):
    def test_total_and_specific_transfer(self):
        texts = {l: [r["text"] for r in st.read_jsonl(ROOT / f"data/processed/phase5/eval/flores_devtest/{l}.jsonl")]
                 for l in pc.LANGS}
        if not all(texts.values()):
            self.skipTest("FLORES evaluation data not available locally")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            def write(label, factor):
                (d / "ev").mkdir(exist_ok=True)
                for l in pc.LANGS:
                    with open(d / "ev" / f"{label}_{l}_per_example.jsonl", "w") as f:
                        for t in texts[l]:
                            nb = len(t.encode())
                            f.write(json.dumps({"text": t, "nll_nats": nb * factor, "utf8_bytes": nb}) + "\n")
            write("base", 1.0)
            for s, (fa, fc) in {1: (0.70, 0.80), 2: (0.72, 0.81), 3: (0.69, 0.79)}.items():
                write(f"hi_s{s}", fa)
                write(f"ctl_s{s}", fc)
            rel = str((d / "ev").relative_to(ROOT)) if str(d).startswith(str(ROOT)) else str(d / "ev")
            reg = {"base": {"dir": rel, "label": "base"},
                   "conditions": {"hi": {s: {"dir": rel, "label": f"hi_s{s}"} for s in (1, 2, 3)},
                                  "ctl": {s: {"dir": rel, "label": f"ctl_s{s}"} for s in (1, 2, 3)}},
                   "controls": {"ctl": ["hi"]}}
            import yaml
            (d / "reg.yaml").write_text(yaml.safe_dump(reg))
            td.main(["--registry", str(d / "reg.yaml"), "--out", str(d / "out")])
            summ = json.loads((d / "out/summary.json").read_text())
            hi_en = next(r for r in summ["total"] if r["condition"] == "hi" and r["eval_language"] == "en")
            self.assertAlmostEqual(hi_en["mean"], np.mean([0.30, 0.28, 0.31]) / math.log(2), places=9)
            spec = next(r for r in summ["specific"] if r["eval_language"] == "en")
            self.assertAlmostEqual(spec["mean"], np.mean([0.10, 0.09, 0.10]) / math.log(2), places=9)
            self.assertTrue((d / "out/transfer_total_heatmap.png").is_file())


class TestTrainingPlan(unittest.TestCase):
    def setUp(self):
        self.design = pc.load_yaml(ROOT / "configs/phase7/experiment_design.yaml")

    def test_schedule_matched_budget(self):
        spec = rpt.run_spec(self.design, "B", "hi", 42)
        self.assertEqual(spec["budget"], 66667)
        self.assertEqual(math.ceil(spec["budget"] / 2048), 33)

    def test_control_maps_to_language_slot(self):
        spec = rpt.run_spec(self.design, "control", "shuffled_bn", 42)
        self.assertEqual(spec["slot"], "bn")
        self.assertTrue(str(spec["data_dir"]).endswith("data/processed/phase7/word_shuffled"))

    def test_blocked_control_is_reported(self):
        with self.assertRaises(SystemExit) as cm:
            rpt.run_spec(self.design, "control", "tamil_domain", 42)
        self.assertIn("blocked", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
