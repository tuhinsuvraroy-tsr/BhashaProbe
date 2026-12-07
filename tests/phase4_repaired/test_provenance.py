"""Output-safety and seed/hash provenance tests (temporary directories only)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ._helpers import ROOT
from analyze_gradients import ProvenanceError, load_verified_run, analyze
from p4r_common import LANGS, finalize_output_dir, new_output_dir, sha256_file


def write_run(run_dir: Path, seed: int, state="abc", tamper=None):
    run_dir.mkdir(parents=True)
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.v_proj.weight"]
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(2, 3, 4))
    grams_blocks = np.einsum("tli,tki->tlk", v, v)[None].repeat(2, axis=0)
    np.savez_compressed(run_dir / "gradients.npz", seed=np.array(seed),
                        languages=np.array(LANGS), param_names=np.array(names),
                        param_shapes=np.array(["[2, 2]", "[1, 2]"]),
                        grams_blocks=grams_blocks, grams_total=grams_blocks[0],
                        block_tokens=np.full((2, 3), 64), state_hash=np.array(state))
    meta = {"seed": seed, "mode": "full", "run_name": "t", "model_revision": "r",
            "state_hash_sha256": state, "parameters": {"names": names},
            "artifacts": {"gradients.npz": {"sha256": sha256_file(run_dir / "gradients.npz")}}}
    if tamper:
        tamper(meta)
    (run_dir / "metadata.json").write_text(json.dumps(meta))


class TestProvenance(unittest.TestCase):
    def test_consistent_run_is_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            write_run(Path(d) / "seed_42", 42)
            meta, data, names = load_verified_run(Path(d) / "seed_42")
            self.assertEqual(int(data["seed"]), meta["seed"])
            self.assertEqual(analyze(Path(d) / "seed_42")["source"]["seed"], 42)

    def test_seed_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            write_run(Path(d) / "r", 42, tamper=lambda m: m.update(seed=2026))
            with self.assertRaisesRegex(ProvenanceError, "Seed mismatch"):
                load_verified_run(Path(d) / "r")

    def test_replaced_npz_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            write_run(Path(d) / "a", 42)
            write_run(Path(d) / "b", 2026)
            (Path(d) / "a" / "gradients.npz").write_bytes(
                (Path(d) / "b" / "gradients.npz").read_bytes())
            with self.assertRaisesRegex(ProvenanceError, "hash"):
                load_verified_run(Path(d) / "a")

    def test_state_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            write_run(Path(d) / "r", 1, tamper=lambda m: m.update(state_hash_sha256="zzz"))
            with self.assertRaisesRegex(ProvenanceError, "state"):
                load_verified_run(Path(d) / "r")


class TestOutputGuard(unittest.TestCase):
    def test_protected_locations_are_refused(self):
        for rel in ("results/phase4/new_run", "results/phase4/gradients/seed_42",
                    "results/phase5/x", "data/processed/x", "src/analysis/x",
                    "audit_readonly/x"):
            target = ROOT / rel
            existed = target.exists()
            parent_listing = sorted(p.name for p in target.parent.iterdir()) \
                if target.parent.exists() else None
            with self.assertRaises(PermissionError, msg=rel):
                new_output_dir(target)
            self.assertEqual(target.exists(), existed, rel)
            if parent_listing is not None:  # no staging directory was created
                self.assertEqual(sorted(p.name for p in target.parent.iterdir()),
                                 parent_listing, rel)

    def test_existing_target_is_refused_and_new_one_finalized(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "out"
            staging = new_output_dir(target)
            (staging / "f.txt").write_text("x")
            finalize_output_dir(staging, target)
            self.assertTrue((target / "f.txt").exists())
            with self.assertRaises(FileExistsError):
                new_output_dir(target)

    def test_repaired_root_is_not_protected(self):
        from p4r_common import DEFAULT_OUTPUT_ROOT, _is_protected
        self.assertFalse(_is_protected(DEFAULT_OUTPUT_ROOT / "gradients" / "x"))
        self.assertTrue(_is_protected(ROOT / "results" / "phase4" / "x"))


if __name__ == "__main__":
    unittest.main()
