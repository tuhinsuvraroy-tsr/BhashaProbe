"""Clean, deduplicate and split the raw Samanantar samples into
data/processed/translation/samanantar/<pair>/{train,validation,test}.jsonl
(Phase 2).  Phase 5 builds its own splits from these with
scripts/phase5/prepare_phase5.py.
"""
import argparse
import json
import hashlib
import re
import unicodedata

from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data/raw/samanantar"
OUTPUT_DIR = ROOT / "data/processed/translation/samanantar"

LANGUAGES = ["hi", "bn"]


def normalize_text(text):

    # Preserve the original script and Unicode characters.
    text = unicodedata.normalize("NFC", text)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def assign_split(source_text):

    # Same English source must always receive the same split.
    digest = hashlib.sha256(
        source_text.casefold().encode("utf-8")
    ).hexdigest()

    bucket = int(digest[:8], 16) % 100

    if bucket < 80:
        return "train"

    elif bucket < 90:
        return "validation"

    return "test"


def load_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8") as f:

        for line in f:

            if line.strip():
                records.append(json.loads(line))

    return records


def save_jsonl(records, path):

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def process_language(lang):

    pair = f"en-{lang}"

    raw_file = RAW_DIR / pair / "sample.jsonl"

    records = load_jsonl(raw_file)

    cleaned = []
    seen_pairs = set()

    stats = defaultdict(int)

    for row in records:

        stats["original"] += 1

        source = normalize_text(
            row["source_text"]
        )

        target = normalize_text(
            row["target_text"]
        )

        if not source or not target:
            stats["empty"] += 1
            continue

        if source.casefold() == target.casefold():
            stats["identical"] += 1
            continue

        if len(source) < 5 or len(target) < 2:
            stats["too_short"] += 1
            continue

        if len(source) > 2000 or len(target) > 2000:
            stats["too_long"] += 1
            continue

        key = (source.casefold(), target.casefold())

        if key in seen_pairs:
            stats["duplicates"] += 1
            continue

        seen_pairs.add(key)

        split = assign_split(source)

        cleaned.append({
            "id": f"samanantar_{lang}_{row['source_idx']}",
            "dataset": "samanantar",
            "source_language": "en",
            "target_language": lang,
            "source_text": source,
            "target_text": target,
            "data_source": row.get("data_source"),
            "split": split
        })

        stats["kept"] += 1

    # Save each split independently.
    for split in ["train", "validation", "test"]:

        split_records = [
            r for r in cleaned
            if r["split"] == split
        ]

        save_jsonl(
            split_records,
            OUTPUT_DIR / pair / f"{split}.jsonl"
        )

        stats[f"{split}_count"] = len(split_records)

    print(f"\nResults for {pair}")

    for key, value in stats.items():
        print(f"{key}: {value}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = ap.parse_args()
    out = OUTPUT_DIR
    if out.exists() and any(out.rglob("*.json*")) and not args.overwrite:
        raise SystemExit(f"{out} already contains data; pass --overwrite to replace it")

    for lang in LANGUAGES:
        process_language(lang)


if __name__ == "__main__":
    main()
