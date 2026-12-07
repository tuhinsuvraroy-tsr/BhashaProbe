"""Shared Phase 7 helpers: adapter resolution by metadata, paths, hashing.

Adapters are selected from their run_metadata.json (condition, seed, token
budget, tokens consumed), never from a directory name.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "phase4_repaired", ROOT / "scripts" / "phase7"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

LANGS = ("en", "hi", "bn")
PAIRS = (("en", "hi"), ("en", "bn"), ("hi", "bn"))
MODEL_ID = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
PHASE5_ROOT = ROOT / "results" / "phase5"
PHASE7_RESULTS = ROOT / "results" / "phase7"
BASE_REPRESENTATIONS = ROOT / "results" / "phase4_repaired" / "representations" / "flores_dev_n997"


class ResolutionError(RuntimeError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def adapter_candidates(condition, seed, root=PHASE5_ROOT):
    out = []
    for d in sorted((Path(root) / condition / f"seed_{seed}").glob("*_tokens")):
        meta_path = d / "run_metadata.json"
        if not (d / "adapter_model.safetensors").is_file() or not meta_path.is_file():
            continue
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        out.append({"path": d, "condition": m.get("condition"), "seed": m.get("seed"),
                    "budget": m.get("token_budget_requested"), "tokens": m.get("tokens_consumed"),
                    "max_length": m.get("max_length"), "revision": m.get("model_revision")})
    return out


def resolve_adapter(condition, seed, kind="final", budget=200_000, root=PHASE5_ROOT,
                    midrun_fraction=(0.30, 0.37), max_length=512, revision=MODEL_REVISION):
    """Return the unique adapter directory of a ``budget``-token run.

    kind="final": tokens_consumed >= budget.  kind="midrun": tokens_consumed in
    midrun_fraction * budget (Phase 5 saved the ~1/3 checkpoint).  Raises if
    zero or several adapters qualify.
    """
    cands = [c for c in adapter_candidates(condition, seed, root)
             if c["condition"] == condition and c["seed"] == seed and c["budget"] == budget
             and c["max_length"] == max_length and c["revision"] in (None, revision)]
    if kind == "final":
        cands = [c for c in cands if c["tokens"] is not None and c["tokens"] >= budget]
    elif kind == "midrun":
        lo, hi = (f * budget for f in midrun_fraction)
        cands = [c for c in cands if c["tokens"] is not None and lo <= c["tokens"] <= hi]
    else:
        raise ValueError(kind)
    if len(cands) != 1:
        raise ResolutionError(f"{condition}/seed_{seed} {kind}: {len(cands)} matching adapters "
                              f"({[str(c['path']) for c in cands]})")
    return cands[0]


def relative(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)
