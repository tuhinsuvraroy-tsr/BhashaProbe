"""Shared utilities for the repaired Phase 4 analysis.

Everything here mirrors Phase 5 (``scripts/phase5/train_lora.py``) where the
two must agree: model id and pinned revision, LoRA configuration, sentence
formatting (EOS boundary marker + text, max_length 512), seeding and the
per-language sampling stream.  Original Phase 4/5 artifacts are protected by
``new_output_dir``: it refuses protected locations and existing directories.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
LANGS = ("en", "hi", "bn")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "phase4_repaired"

# Phase 5 LoRA configuration (train_lora.py:153-157 and every adapter_config.json).
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGETS = ("q_proj", "v_proj")

# Phase 5 defaults (train_lora.py:95-100, 164-169).
PHASE5_MAX_LENGTH = 512
PHASE5_TOKENS_PER_UPDATE = 2048
PHASE5_LR = 2e-4
PHASE5_WEIGHT_DECAY = 0.01
PHASE5_STREAM_SEED_STRIDE = 1009

# Locations that must never be written by the repaired analysis.
PROTECTED = [PROJECT_ROOT / p for p in (
    "results/phase3", "results/phase4", "results/phase5", "data", "src",
    "scripts/phase5", "scripts/data", "reports", "backups", "audit_readonly",
    "tests/test_cka.py", "tests/test_phase4_numerics.py",
)]


# ----------------------------------------------------------------------------
# Seeding and devices
# ----------------------------------------------------------------------------
def seed_all(seed: int) -> None:
    """Identical to Phase 5 ``seed_all``."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def device_and_dtype(requested: str = "auto"):
    """``auto`` reproduces Phase 5: CUDA bf16/fp16, MPS fp16, CPU fp32."""
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
        auto = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif torch.backends.mps.is_available():
        device, auto = torch.device("mps"), torch.float16
    else:
        device, auto = torch.device("cpu"), torch.float32
    table = {"auto": auto, "float16": torch.float16,
             "bfloat16": torch.bfloat16, "float32": torch.float32}
    if requested not in table:
        raise ValueError(f"Unsupported dtype {requested!r}")
    return device, table[requested]


# ----------------------------------------------------------------------------
# Model loading (pinned revision, no silent downloads)
# ----------------------------------------------------------------------------
def load_tokenizer(revision: str = MODEL_REVISION, allow_download: bool = False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision,
                                        local_files_only=not allow_download)
    if tok.eos_token_id is None:
        raise ValueError("Tokenizer has no EOS token.")
    return tok


def load_base_model(dtype, device, revision: str = MODEL_REVISION,
                    allow_download: bool = False):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, dtype=dtype, low_cpu_mem_usage=True,
        local_files_only=not allow_download,
    )
    model.to(device)
    model.config.use_cache = False
    return model


def phase5_lora_config():
    from peft import LoraConfig

    return LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      bias="none", task_type="CAUSAL_LM",
                      target_modules=list(LORA_TARGETS))


# ----------------------------------------------------------------------------
# Phase 5 sentence formatting
# ----------------------------------------------------------------------------
def format_phase5(text_ids, eos_id: int, max_length: int, policy: str):
    """Return (ids, status).  ids = [EOS] + text_ids exactly as Phase 5.

    policy="truncate" reproduces Phase 5 (keeps the first max_length-1 text
    tokens); policy="exclude" drops the sentence.  status is one of
    "ok", "truncated", "excluded", "empty".
    """
    text_ids = list(text_ids)
    status = "ok"
    if len(text_ids) + 1 > max_length:
        if policy == "exclude":
            return None, "excluded"
        if policy != "truncate":
            raise ValueError(f"Unknown truncation policy {policy!r}")
        text_ids = text_ids[: max_length - 1]
        status = "truncated"
    ids = [eos_id] + text_ids
    if len(ids) < 2:
        return None, "empty"
    return ids, status


def tokenize_texts(texts, tokenizer, max_length: int, policy: str):
    """Tokenize like Phase 5.  Returns (examples, stats).

    Each example: {"index": i, "ids": [...], "n_pred": len(ids)-1,
    "status": ..., "full_text_tokens": n}.
    """
    examples, stats = [], {"input_sentences": len(texts), "kept": 0, "excluded": 0,
                           "truncated": 0, "empty": 0, "excluded_text_tokens": 0,
                           "truncated_tokens_dropped": 0, "predicted_tokens": 0}
    for i, text in enumerate(texts):
        text_ids = tokenizer.encode(text, add_special_tokens=False)
        ids, status = format_phase5(text_ids, tokenizer.eos_token_id, max_length, policy)
        if status == "excluded":
            stats["excluded"] += 1
            stats["excluded_text_tokens"] += len(text_ids)
            continue
        if status == "empty":
            stats["empty"] += 1
            continue
        if status == "truncated":
            stats["truncated"] += 1
            stats["truncated_tokens_dropped"] += len(text_ids) - (max_length - 1)
        examples.append({"index": i, "ids": ids, "n_pred": len(ids) - 1,
                         "status": status, "full_text_tokens": len(text_ids)})
        stats["kept"] += 1
        stats["predicted_tokens"] += len(ids) - 1
    return examples, stats


class Stream:
    """Phase 5 ``Stream`` (train_lora.py:55-68), with recycling made explicit.

    With ``allow_recycle=False`` exhausting the pool raises instead of silently
    reshuffling and repeating examples.
    """

    def __init__(self, examples, seed: int, allow_recycle: bool = False):
        if not examples:
            raise ValueError("Empty stream.")
        self.examples = examples
        self.rng = random.Random(seed)
        self.order = list(range(len(examples)))
        self.rng.shuffle(self.order)
        self.pos = 0
        self.allow_recycle = allow_recycle
        self.recycled = 0

    def next(self):
        if self.pos >= len(self.order):
            if not self.allow_recycle:
                raise RuntimeError("Stream exhausted; refusing to recycle examples.")
            self.rng.shuffle(self.order)
            self.pos = 0
            self.recycled += 1
        item = self.examples[self.order[self.pos]]
        self.pos += 1
        return item


# ----------------------------------------------------------------------------
# Data access
# ----------------------------------------------------------------------------
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip().casefold()


def load_phase5_split(split: str, lang: str):
    path = PROJECT_ROOT / "data/processed/phase5" / split / f"{lang}.jsonl"
    rows = read_jsonl(path)
    return [r["text"] for r in rows], path


FLORES_FIELDS = {"en": "sentence_eng_Latn", "hi": "sentence_hin_Deva",
                 "bn": "sentence_ben_Beng"}


def load_flores_aligned(split: str = "dev"):
    """3-way aligned FLORES rows from the already-downloaded raw files."""
    hi_path = PROJECT_ROOT / f"data/raw/flores200/en-hi/{split}.jsonl"
    bn_path = PROJECT_ROOT / f"data/raw/flores200/en-bn/{split}.jsonl"
    hi_rows, bn_rows = read_jsonl(hi_path), read_jsonl(bn_path)
    if len(hi_rows) != len(bn_rows):
        raise ValueError("FLORES en-hi and en-bn files differ in length.")
    rows = []
    for i, (a, b) in enumerate(zip(hi_rows, bn_rows)):
        if norm_text(a[FLORES_FIELDS["en"]]) != norm_text(b[FLORES_FIELDS["en"]]):
            raise ValueError(f"FLORES English misalignment at row {i}.")
        rows.append({"row": i, "id": a.get("id"), "url": a.get("URL"),
                     "en": a[FLORES_FIELDS["en"]], "hi": a[FLORES_FIELDS["hi"]],
                     "bn": b[FLORES_FIELDS["bn"]]})
    return rows, [hi_path, bn_path]


# ----------------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info():
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    status = run("status", "--porcelain", "--", "scripts/phase4_repaired")
    return {"commit": run("rev-parse", "HEAD"),
            "phase4_repaired_scripts_uncommitted": bool(status) if status is not None else None}


def environment_info():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "torch", "transformers", "peft"):
        try:
            info[name] = __import__(name).__version__
        except Exception:
            info[name] = None
    return info


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, payload) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")


# ----------------------------------------------------------------------------
# Output safety
# ----------------------------------------------------------------------------
def _is_protected(path: Path) -> bool:
    path = path.resolve()
    for p in PROTECTED:
        p = p.resolve()
        if path == p or path.is_relative_to(p):
            return True
    return False


def new_output_dir(final_dir) -> Path:
    """Create and return a staging directory for ``final_dir``.

    Refuses protected locations and existing targets, so original Phase 3/4/5
    artifacts (and earlier repaired runs) can never be overwritten.  Call
    ``finalize_output_dir`` to move staging into place atomically.
    """
    final_dir = Path(final_dir).resolve()
    if _is_protected(final_dir):
        raise PermissionError(f"Refusing to write into protected location: {final_dir}")
    if final_dir.exists():
        raise FileExistsError(f"Output already exists; choose a new path: {final_dir}")
    staging = final_dir.with_name(final_dir.name + f".staging-{os.getpid()}")
    if staging.exists():
        raise FileExistsError(f"Stale staging directory exists: {staging}")
    staging.mkdir(parents=True)
    return staging


def finalize_output_dir(staging: Path, final_dir) -> Path:
    final_dir = Path(final_dir).resolve()
    if final_dir.exists():
        raise FileExistsError(f"Output appeared while running: {final_dir}")
    staging.rename(final_dir)
    return final_dir


def abandon_output_dir(staging: Path) -> None:
    if staging is not None and staging.exists() and ".staging-" in staging.name:
        shutil.rmtree(staging)


def print_json(payload) -> None:
    json.dump(payload, sys.stdout, indent=2, ensure_ascii=False)
    sys.stdout.write("\n")
