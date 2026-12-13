"""Download a 10,000-pair sample per language (EN-HI, EN-BN) of Samanantar
(`ai4bharat/samanantar`, streaming shuffle with seed 42, buffer 100,000) to
data/raw/samanantar/<pair>/sample.jsonl.

Verify against data/manifests/checksums.sha256 after downloading.
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]

DATASET_NAME = "ai4bharat/samanantar"

LANGUAGES = {
    "hi": "en-hi",
    "bn": "en-bn",
}

SAMPLES_PER_LANGUAGE = 10_000
RANDOM_SEED = 42
BUFFER_SIZE = 100_000


def download_language(lang_code, pair_name):

    output_dir = ROOT / "data/raw/samanantar" / pair_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "sample.jsonl"

    print(f"\nDownloading English-{lang_code}...")

    dataset = load_dataset(
        DATASET_NAME,
        lang_code,
        split="train",
        streaming=True
    )

    # Shuffle a bounded streaming buffer.
    dataset = dataset.shuffle(
        seed=RANDOM_SEED,
        buffer_size=BUFFER_SIZE
    )

    saved = 0

    with output_file.open("w", encoding="utf-8") as f:

        for row in dataset:

            source = row.get("src", "").strip()
            target = row.get("tgt", "").strip()

            if not source or not target:
                continue

            record = {
                "dataset": DATASET_NAME,
                "language_pair": pair_name,
                "source_language": "en",
                "target_language": lang_code,
                "source_idx": row.get("idx"),
                "source_text": source,
                "target_text": target,
                "data_source": row.get("data_source")
            }

            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            saved += 1

            if saved % 1000 == 0:
                print(f"Saved {saved} examples")

            if saved >= SAMPLES_PER_LANGUAGE:
                break

    print(f"Completed: {output_file}")
    print(f"Total examples: {saved}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = ap.parse_args()
    out = ROOT / "data/raw/samanantar"
    if out.exists() and any(out.rglob("*.json*")) and not args.overwrite:
        raise SystemExit(f"{out} already contains data; pass --overwrite to replace it")

    for lang_code, pair_name in LANGUAGES.items():
        download_language(lang_code, pair_name)


if __name__ == "__main__":
    main()
