import argparse
import unicodedata
from pathlib import Path

from evaluation.common import (
    load_records,
    find_language_text,
    save_jsonl,
)


def normalize_for_alignment(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def load_aligned_flores(root, limit=None):
    root = Path(root)

    en_hi_path = root / "en-hi" / "dev.jsonl"
    en_bn_path = root / "en-bn" / "dev.jsonl"

    if not en_hi_path.exists():
        raise FileNotFoundError(en_hi_path)

    if not en_bn_path.exists():
        raise FileNotFoundError(en_bn_path)

    en_hi = load_records(en_hi_path)
    en_bn = load_records(en_bn_path)

    if len(en_hi) != len(en_bn):
        raise ValueError(
            "The en-hi and en-bn FLORES dev files have "
            f"different row counts: {len(en_hi)} vs {len(en_bn)}"
        )

    aligned = []

    for index, (hi_row, bn_row) in enumerate(zip(en_hi, en_bn)):
        english_hi = find_language_text(hi_row, "en")
        english_bn = find_language_text(bn_row, "en")

        normalized_hi = normalize_for_alignment(english_hi)
        normalized_bn = normalize_for_alignment(english_bn)

        if normalized_hi != normalized_bn:
            raise ValueError(
                "FLORES rows are not aligned at index "
                f"{index}.\n"
                f"en-hi English: {english_hi}\n"
                f"en-bn English: {english_bn}"
            )

        hindi = find_language_text(hi_row, "hi")
        bengali = find_language_text(bn_row, "bn")

        aligned.append({
            "id": index,
            "en": english_hi,
            "hi": hindi,
            "bn": bengali,
        })

    if limit is not None:
        aligned = aligned[:limit]

    if not aligned:
        raise ValueError("No aligned examples found.")

    return aligned


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="data/raw/flores200",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=128,
    )

    args = parser.parse_args()

    records = load_aligned_flores(
        args.root,
        limit=args.limit,
    )

    output_path = (
        "results/phase4/representations/aligned_examples.jsonl"
    )

    save_jsonl(records, output_path)

    print("Aligned examples:", len(records))
    print("Saved:", output_path)
    print("\nFirst aligned example:")

    for key, value in records[0].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()