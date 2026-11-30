#!/usr/bin/env python3
"""Build monolingual EN/HI/BN Phase-5 datasets from existing Samanantar + FLORES files."""
from __future__ import annotations
import argparse, json, re, unicodedata
from pathlib import Path
from collections import OrderedDict

ROOT = Path(__file__).resolve().parents[2]

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
    return rows

def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip().casefold()

def text_for_lang(row, lang):
    aliases = {
        "en": ["en", "eng", "english", "eng_Latn", "sentence_eng_Latn",
               "source", "src", "source_text", "sentence"],
        "hi": ["hi", "hin", "hindi", "hin_Deva", "sentence_hin_Deva",
               "target", "tgt", "target_text"],
        "bn": ["bn", "ben", "bengali", "ben_Beng", "sentence_ben_Beng",
               "target", "tgt", "target_text"],
    }
    for key in aliases[lang]:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None

def add_unique(store, text, lang, source_file, row):
    if not text:
        return
    key = norm(text)
    if not key or key in store:
        return
    store[key] = {
        "text": unicodedata.normalize("NFC", re.sub(r"\s+", " ", text)).strip(),
        "lang": lang,
        "source_file": str(source_file),
        "source_id": str(row.get("id", row.get("source_idx", ""))),
    }

def pair_texts(row, target_lang, path, line_hint):
    # Prefer explicit source/target fields; otherwise use language-specific fields.
    en = text_for_lang(row, "en")
    target = text_for_lang(row, target_lang)
    if en and target:
        return en, target
    keys = list(row.keys())
    raise KeyError(
        f"Could not identify EN/{target_lang} text fields in {path} ({line_hint}). "
        f"Available keys: {keys}. Add the actual field names to text_for_lang()."
    )

def load_pair(path, target_lang):
    rows = read_jsonl(path)
    pairs = []
    for i, row in enumerate(rows, 1):
        en, tgt = pair_texts(row, target_lang, path, i)
        pairs.append((en, tgt, row))
    return pairs

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    out = (args.output or root / "data/processed/phase5").resolve()

    pairs = {
        "en-hi": {
            "train": root/"data/processed/translation/samanantar/en-hi/train.jsonl",
            "validation": root/"data/processed/translation/samanantar/en-hi/validation.jsonl",
        },
        "en-bn": {
            "train": root/"data/processed/translation/samanantar/en-bn/train.jsonl",
            "validation": root/"data/processed/translation/samanantar/en-bn/validation.jsonl",
        },
    }
    stores = {split: {lang: OrderedDict() for lang in ("en", "hi", "bn")}
              for split in ("train", "validation")}

    for pair_name, files in pairs.items():
        target_lang = "hi" if pair_name == "en-hi" else "bn"
        for split, path in files.items():
            if not path.exists():
                raise FileNotFoundError(f"Required existing processed split not found: {path}")
            for en, tgt, row in load_pair(path, target_lang):
                add_unique(stores[split]["en"], en, "en", path, row)
                add_unique(stores[split][target_lang], tgt, target_lang, path, row)

    # Construct FLORES devtest from the already-downloaded raw files.
    flores_hi = root/"data/raw/flores200/en-hi/devtest.jsonl"
    flores_bn = root/"data/raw/flores200/en-bn/devtest.jsonl"
    if not flores_hi.exists() or not flores_bn.exists():
        raise FileNotFoundError("FLORES devtest files not found at the expected paths.")
    eval_store = {lang: OrderedDict() for lang in ("en", "hi", "bn")}
    hi_pairs = load_pair(flores_hi, "hi")
    bn_pairs = load_pair(flores_bn, "bn")
    if len(hi_pairs) != len(bn_pairs):
        raise ValueError("FLORES EN-HI and EN-BN devtest files have different row counts.")
    for i, ((en_hi, hi, row_hi), (en_bn, bn, row_bn)) in enumerate(zip(hi_pairs, bn_pairs)):
        if norm(en_hi) != norm(en_bn):
            raise ValueError(f"FLORES English alignment mismatch at row {i}.")
        add_unique(eval_store["en"], en_hi, "en", flores_hi, row_hi)
        add_unique(eval_store["hi"], hi, "hi", flores_hi, row_hi)
        add_unique(eval_store["bn"], bn, "bn", flores_bn, row_bn)

    report = {"source": "existing processed Samanantar; FLORES devtest",
              "counts": {}, "exact_eval_overlap_removed_from_train": {},
              "train_validation_overlap_removed": {}}

    for lang in ("en", "hi", "bn"):
        val_keys = set(stores["validation"][lang].keys())
        before_tv = len(stores["train"][lang])
        stores["train"][lang] = OrderedDict(
            (k, v) for k, v in stores["train"][lang].items() if k not in val_keys
        )
        report["train_validation_overlap_removed"][lang] = before_tv-len(stores["train"][lang])

        eval_keys = set(eval_store[lang].keys())
        before = len(stores["train"][lang])
        stores["train"][lang] = OrderedDict(
            (k, v) for k, v in stores["train"][lang].items() if k not in eval_keys
        )
        report["exact_eval_overlap_removed_from_train"][lang] = before-len(stores["train"][lang])

        for split in ("train", "validation"):
            rows = list(stores[split][lang].values())
            write_jsonl(out/split/f"{lang}.jsonl", rows)
            report["counts"][f"{split}_{lang}"] = len(rows)
        eval_rows = list(eval_store[lang].values())
        write_jsonl(out/"eval"/"flores_devtest"/f"{lang}.jsonl", eval_rows)
        report["counts"][f"flores_devtest_{lang}"] = len(eval_rows)

    report_path = out/"preparation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nPrepared data written to: {out}")

if __name__ == "__main__":
    main()
