#!/usr/bin/env python3
"""Token-shuffled sentence control (Experiment C).

For every sentence of the Phase 5 training and validation splits (EN, HI, BN):
  1. tokenize with the pinned Qwen3-4B tokenizer exactly as Phase 5 training
     does (``tokenizer.encode(text, add_special_tokens=False)``), apply the
     Phase 5 length limit (511 text tokens after the [EOS] marker) FIRST;
  2. permute the token ids within that sentence with a deterministic RNG
     (seed derived from the shuffle seed, language, split, position and
     source id);
  3. store the permuted ids.  The trainer adds the [EOS] marker in front, so
     the sentence boundary and the Phase 5 objective are unchanged.

Preserved: token count, token multiset (so vocabulary, script and subword
inventory), sentence boundaries, split membership, file order.  Destroyed:
token order, including the order of subword pieces inside words.  Splits are
shuffled separately; the FLORES evaluation data are never read or written.

What the control can and cannot establish is documented in
reports/phase7/FINAL_PROGRAMME_ANALYSIS_PLAN.md.  It is NOT language-free
text: it carries the lexical and subword statistics of each language.

Output: data/processed/phase7/token_shuffled/{train,validation}/{lang}.jsonl
plus MANIFEST.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "hi", "bn")
SPLITS = ("train", "validation")
MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sentence_rng(shuffle_seed, lang, split, position, source_id):
    key = f"{shuffle_seed}|{lang}|{split}|{position}|{source_id}".encode()
    return random.Random(int(hashlib.sha256(key).hexdigest()[:16], 16))


def shuffle_ids(ids, rng):
    out = list(ids)
    rng.shuffle(out)
    return out


def build(out_dir, shuffle_seed, tokenizer, src=ROOT / "data/processed/phase5", max_length=512):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        raise FileExistsError(tmp)
    stats, files = {}, {}
    for split in SPLITS:
        (tmp / split).mkdir(parents=True)
        for lang in LANGS:
            path = Path(src) / split / f"{lang}.jsonl"
            rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            s = {"sentences": len(rows), "tokens": 0, "truncated": 0, "unchanged_order": 0,
                 "length_le_1": 0, "source_sha256": sha256_file(path)}
            lines = []
            for i, row in enumerate(rows):
                ids = tokenizer.encode(row["text"], add_special_tokens=False)
                if len(ids) + 1 > max_length:
                    s["truncated"] += 1
                    ids = ids[:max_length - 1]
                sid = row.get("source_id", row.get("id", i))
                perm = shuffle_ids(ids, sentence_rng(shuffle_seed, lang, split, i, sid))
                if len(perm) != len(ids) or Counter(perm) != Counter(ids):
                    raise AssertionError("shuffle changed the token multiset")
                s["tokens"] += len(ids)
                s["unchanged_order"] += int(perm == ids)
                s["length_le_1"] += int(len(ids) <= 1)
                lines.append(json.dumps({"position": i, "source_id": sid, "input_ids": perm,
                                         "n_tokens": len(perm)}) + "\n")
            (tmp / split / f"{lang}.jsonl").write_text("".join(lines), encoding="utf-8")
            files[f"{split}/{lang}.jsonl"] = sha256_file(tmp / split / f"{lang}.jsonl")
            stats[f"{split}_{lang}"] = s
    tok_file = Path(tokenizer.name_or_path)
    manifest = {"control": "token_shuffled", "shuffle_seed": shuffle_seed, "tokenizer": MODEL_ID,
                "tokenizer_revision": REVISION, "max_length": max_length, "source_dir": str(Path(src).relative_to(ROOT)),
                "description": __doc__.split("\n\n")[1], "files": files, "stats": stats,
                "format": "one JSON object per line: position, source_id, input_ids (permuted text-token ids, "
                          "no [EOS]), n_tokens"}
    (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.rename(out_dir)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/phase7/token_shuffled")
    ap.add_argument("--shuffle-seed", type=int, default=20261211)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    m = build(args.out, args.shuffle_seed, tok)
    for k, v in m["stats"].items():
        print(k, v)
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
