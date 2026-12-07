"""Phase 6A test helpers: tiny random Qwen3 + Phase-5-style LoRA adapter saved
to and reloaded from a temporary directory (no downloads, CPU only)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts" / "phase6", ROOT / "scripts" / "phase4_repaired"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

EOS = 1
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, LAYERS = 32, 4, 2, 8, 2
VOCAB = {"en": (5, 20), "hi": (18, 34), "bn": (30, 46)}


def tiny_base(seed=0):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=50, hidden_size=HIDDEN, intermediate_size=64,
                      num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                      num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM,
                      max_position_embeddings=128, tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg).float()
    model.config.use_cache = False
    return model


def save_trained_like_adapter(directory, seed=0, zero_b=False, revision="rev-test",
                              condition="multi", ckpt_seed=42):
    """Fresh Phase 5 LoRA on the tiny model; lora_B randomised (as after
    training) unless zero_b.  Writes adapter + run_metadata.json."""
    import torch
    from peft import get_peft_model
    from p4r_common import phase5_lora_config

    model = get_peft_model(tiny_base(seed), phase5_lora_config())
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n and not zero_b:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    model.save_pretrained(directory)
    (Path(directory) / "run_metadata.json").write_text(json.dumps(
        {"condition": condition, "seed": ckpt_seed, "model_revision": revision,
         "tokens_consumed": 1234}))
    return Path(directory)


def load_adapter(directory, seed=0):
    from peft import PeftModel

    model = PeftModel.from_pretrained(tiny_base(seed), str(directory), is_trainable=True)
    model.eval()
    return model


def synthetic_pool(lang, n, seed, min_len=3, max_len=24):
    lo, hi = VOCAB[lang]
    rng = random.Random(f"{lang}|{seed}")
    out = []
    for i in range(n):
        length = rng.randint(min_len, max_len)
        ids = [EOS] + [rng.randrange(lo, hi) for _ in range(length)]
        out.append({"index": i, "example_id": f"{lang}:{i}", "source_id": f"s{i}",
                    "ids": ids, "n_pred": len(ids) - 1})
    return out
