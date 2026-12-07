"""Phase 7 test helpers (synthetic data only)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts" / "phase7", ROOT / "scripts" / "phase4_repaired"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def make_rep_dir(path, reps, docs, adapter=None, pooling="mean over text tokens (EOS marker excluded)"):
    """Write a representation directory in the extractor's format."""
    path = Path(path)
    path.mkdir(parents=True)
    n, layers, d = next(iter(reps.values())).shape
    for lang, arr in reps.items():
        np.save(path / f"{lang}.npy", arr.astype(np.float32))
    with open(path / "sentences.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"position": i, "flores_row": i, "flores_id": i + 1, "document": docs[i],
                                "text_tokens": {}}) + "\n")
    meta = {"array_shape": [n, layers, d], "pooling": pooling, "max_length": 512,
            "model_revision": "rev", "pooling_dtype": "float32", "adapter": adapter,
            "artifacts": {"sentences.jsonl": {"sha256": hashlib.sha256((path / "sentences.jsonl").read_bytes()).hexdigest()}}}
    (path / "metadata.json").write_text(json.dumps(meta))
    return path


def fake_adapter(path, condition, seed, budget, tokens, max_length=512):
    path = Path(path)
    path.mkdir(parents=True)
    (path / "adapter_model.safetensors").write_bytes(b"x")
    (path / "run_metadata.json").write_text(json.dumps({
        "condition": condition, "seed": seed, "token_budget_requested": budget, "tokens_consumed": tokens,
        "max_length": max_length, "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c"}))
    return path
