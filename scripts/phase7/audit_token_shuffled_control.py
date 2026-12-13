#!/usr/bin/env python3
"""Descriptive audit of the token-shuffled control data (Experiment C).

Written AFTER the control results were seen, to document what the predeclared
control actually changes.  It reads data only; it trains and evaluates nothing
and does not alter the control or any result.

Qwen3-4B uses a byte-level BPE tokenizer.  For scripts that are not well
covered by its merges, a single character can be split over several tokens,
each holding part of the character's UTF-8 bytes.  Permuting tokens within a
sentence then breaks characters, not only word order.  This script measures,
per language and split:

  * partial_token_fraction: fraction of text tokens whose bytes are not a
    complete UTF-8 sequence on their own (a token that is a fragment of a
    character);
  * invalid_sentence_fraction: fraction of sentences whose token bytes, in the
    stored (shuffled) order, do not decode as valid UTF-8; the same for the
    original order (should be 0);
  * replacement_char_fraction: U+FFFD characters per decoded character when
    the shuffled bytes are decoded with errors="replace";
  * the control runs' validation NLL on the shuffled validation split (from
    their own logs), for reference.

Output: results/phase7/integrity/token_shuffled_control_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "hi", "bn")
SPLITS = ("train", "validation")
MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
SEEDS = (42, 123, 2026, 7, 3407)


def bytes_to_unicode():
    """GPT-2 byte <-> unicode table used by byte-level BPE (Qwen2/3 tokenizers)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def token_bytes_table(tokenizer):
    inv = {u: b for b, u in bytes_to_unicode().items()}
    table = {}
    for tok, idx in tokenizer.get_vocab().items():
        try:
            table[idx] = bytes(inv[ch] for ch in tok)
        except KeyError:  # added/special tokens are not byte-level pieces
            table[idx] = None
    return table


def is_complete_utf8(b):
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def audit(tokenizer, data_dir, src_dir):
    table = token_bytes_table(tokenizer)
    out = {}
    for split in SPLITS:
        for lang in LANGS:
            shuf = [json.loads(l) for l in open(Path(data_dir) / split / f"{lang}.jsonl", encoding="utf-8")]
            orig = [json.loads(l) for l in open(Path(src_dir) / split / f"{lang}.jsonl", encoding="utf-8") if l.strip()]
            if len(shuf) != len(orig):
                raise AssertionError(f"{split}/{lang}: sentence count differs")
            n_tok = n_partial = n_bad_shuf = n_bad_orig = n_chars = n_repl = 0
            for row, o in zip(shuf, orig):
                ids = row["input_ids"]
                pieces = [table[i] for i in ids]
                if any(p is None for p in pieces):
                    raise AssertionError("special token inside a text sentence")
                n_tok += len(ids)
                n_partial += sum(not is_complete_utf8(p) for p in pieces)
                sb = b"".join(pieces)
                n_bad_shuf += int(not is_complete_utf8(sb))
                txt = sb.decode("utf-8", errors="replace")
                n_chars += len(txt)
                n_repl += txt.count("�")
                oid = tokenizer.encode(o["text"], add_special_tokens=False)[: len(ids)]
                n_bad_orig += int(not is_complete_utf8(b"".join(table[i] for i in oid)) and len(oid) == len(
                    tokenizer.encode(o["text"], add_special_tokens=False)))
            out[f"{split}_{lang}"] = {
                "sentences": len(shuf), "tokens": n_tok,
                "partial_token_fraction": n_partial / n_tok,
                "invalid_sentence_fraction_shuffled": n_bad_shuf / len(shuf),
                "invalid_sentence_fraction_original_untruncated": n_bad_orig / len(shuf),
                "replacement_char_fraction_shuffled": n_repl / max(n_chars, 1),
            }
            print(split, lang, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[f"{split}_{lang}"].items()},
                  flush=True)
    return out


def control_validation_nll():
    res = {}
    for s in SEEDS:
        p = ROOT / f"results/phase7/shuffled_control/p7C_shufmulti_s{s}/validation_log.jsonl"
        rows = [json.loads(l) for l in open(p)] if p.is_file() else []
        res[str(s)] = [{"tokens": r.get("tokens"), "event": r.get("event"), "validation_nll": r.get("validation_nll")}
                       for r in rows]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/phase7/token_shuffled")
    ap.add_argument("--src-dir", type=Path, default=ROOT / "data/processed/phase5")
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase7/integrity/token_shuffled_control_audit.json")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    result = {"model": MODEL_ID, "revision": REVISION, "written_after_results": True,
              "note": "Descriptive audit of the predeclared control; the control was not changed.",
              "data": audit(tok, args.data_dir, args.src_dir), "control_validation_nll": control_validation_nll()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
