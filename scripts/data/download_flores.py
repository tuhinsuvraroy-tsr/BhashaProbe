"""Download FLORES-200 dev and devtest for English-Hindi and English-Bengali
(Hugging Face `facebook/flores`) to data/raw/flores200/<pair>/{dev,devtest}.jsonl.

Verify against data/manifests/checksums.sha256 after downloading.
"""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]

DATASET_NAME = "facebook/flores"

LANGUAGE_PAIRS = {
    "en-hi": "eng_Latn-hin_Deva",
    "en-bn": "eng_Latn-ben_Beng",
}

SPLITS = ["dev", "devtest"]


def download_pair(pair_name, config_name):

    output_dir = ROOT / "data/raw/flores200" / pair_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:

        print(f"Downloading {pair_name} / {split}")

        dataset = load_dataset(
            DATASET_NAME,
            config_name,
            split=split
        )

        output_file = output_dir / f"{split}.jsonl"

        with output_file.open("w", encoding="utf-8") as f:

            for row in dataset:

                f.write(
                    json.dumps(
                        row,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(f"Saved: {output_file}")
        print(f"Rows: {len(dataset)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = ap.parse_args()
    out = ROOT / "data/raw/flores200"
    if out.exists() and any(out.rglob("*.json*")) and not args.overwrite:
        raise SystemExit(f"{out} already contains data; pass --overwrite to replace it")

    for pair_name, config_name in LANGUAGE_PAIRS.items():
        download_pair(pair_name, config_name)


if __name__ == "__main__":
    main()
