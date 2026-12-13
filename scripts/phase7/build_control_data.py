#!/usr/bin/env python3
"""Build the word-shuffled diagnostic control data for Phase 7 (local data only).

Status: superseded by build_token_shuffled.py (Experiment C); kept because it
produced data/processed/phase7/word_shuffled/, which no result uses.

For each language, every Phase 5 training sentence has its whitespace-separated
words permuted with a seeded RNG (per-sentence seed derived from the sentence
id).  Validation files are copied unchanged so validation NLL stays comparable.
The FLORES evaluation data are never read or written.

This is a diagnostic sequence-statistics control: it removes word order but
keeps the language's vocabulary, script, sentence lengths and the Phase 5
[EOS]+sentence format.  It is NOT a pure format-only control.

Output (refuses to overwrite): data/processed/phase7/word_shuffled/
  train/{en,hi,bn}.jsonl, validation/{en,hi,bn}.jsonl, MANIFEST.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

from p7_common import LANGS, ROOT, relative, sha256_file

SRC = ROOT / "data/processed/phase5"


def shuffle_words(text: str, key: str, seed: int) -> str:
    words = text.split()
    if len(words) < 2:
        return text
    rng = random.Random(f"{seed}|{key}")
    for _ in range(10):
        perm = words[:]
        rng.shuffle(perm)
        if perm != words or len(set(words)) == 1:
            return " ".join(perm)
    return " ".join(perm)


def build(out_dir: Path, seed: int, src: Path = SRC):
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir}")
    staging = out_dir.with_name(out_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "train").mkdir(parents=True)
    (staging / "validation").mkdir(parents=True)
    manifest = {"control": "word_shuffled", "seed": seed, "source_dir": relative(src),
                "description": __doc__.split("\n\n")[1], "files": {}, "sources": {}, "stats": {}}
    for lang in LANGS:
        src_train = src / "train" / f"{lang}.jsonl"
        rows = [json.loads(x) for x in open(src_train, encoding="utf-8") if x.strip()]
        changed = 0
        out_rows = []
        for i, r in enumerate(rows):
            new = shuffle_words(r["text"], str(r.get("source_id", i)), seed)
            changed += new != r["text"]
            out_rows.append({**r, "text": new, "lang": lang, "control": "word_shuffled",
                             "original_text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()})
        with open(staging / "train" / f"{lang}.jsonl", "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        shutil.copyfile(src / "validation" / f"{lang}.jsonl", staging / "validation" / f"{lang}.jsonl")
        manifest["sources"][relative(src_train)] = sha256_file(src_train)
        manifest["stats"][lang] = {"sentences": len(rows), "sentences_changed": changed,
                                   "words_total": sum(len(r["text"].split()) for r in rows)}
    for p in sorted(staging.rglob("*.jsonl")):
        manifest["files"][str(p.relative_to(staging))] = sha256_file(p)
    (staging / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    staging.rename(out_dir)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/phase7/word_shuffled")
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args(argv)
    m = build(args.out, args.seed)
    print(json.dumps(m["stats"], indent=2))
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
