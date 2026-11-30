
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

    for pair_name, config_name in LANGUAGE_PAIRS.items():
        download_pair(pair_name, config_name)


if __name__ == "__main__":
    main()
