"""Test helpers: path setup, a tiny random Qwen3 model (no download) and
synthetic per-language token data."""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "phase4_repaired"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

EOS = 1
LANG_VOCAB = {"en": (5, 20), "hi": (18, 34), "bn": (30, 46)}


def tiny_model(seed: int = 0):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=128, tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg).float()
    model.config.use_cache = False
    return model


def synthetic_examples(lang: str, n: int, seed: int, min_len=3, max_len=20):
    lo, hi = LANG_VOCAB[lang]
    rng = random.Random(f"{lang}-{seed}")
    out = []
    for i in range(n):
        length = rng.randint(min_len, max_len)
        ids = [EOS] + [rng.randrange(lo, hi) for _ in range(length)]
        out.append({"index": i, "ids": ids, "n_pred": len(ids) - 1, "status": "ok",
                    "full_text_tokens": length})
    return out


class FakeTokenizer:
    eos_token_id = EOS

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [5 + (ord(c) % 40) for c in text]


def load_phase5_train_module():
    path = ROOT / "scripts" / "phase5" / "train_lora.py"
    spec = importlib.util.spec_from_file_location("phase5_train_lora", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
