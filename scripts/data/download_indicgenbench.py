"""Download the IndicGenBench CrossSum, XQuAD and XorQA files (HI, BN; dev and
test) from the google-research-datasets GitHub repository to
data/raw/indicgenbench/.  Used only by the Phase 3 baselines.
"""
import argparse
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "google-research-datasets/indic-gen-bench/main"
)

TASKS = {
    "crosssum_in": {
        "languages": ["hi", "bn"],
        "splits": ["dev", "test"],
        # Upstream names these files `crosssum_english-<lang>_<split>.json`.
        # Keep the hyphen before the language code (unlike the other tasks).
        "prefix": "crosssum_english",
    },
    "xquad_in": {
        "languages": ["hi", "bn"],
        "splits": ["dev", "test"],
        "prefix": "xquad",
    },
    "xorqa_in": {
        "languages": ["hi", "bn"],
        "splits": ["dev", "test"],
        "prefix": "xorqa",
    },
}


def download_file(task, filename):

    url = f"{BASE_URL}/{task}/{filename}"

    output_dir = (
        ROOT / "data/raw/indicgenbench" / task
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / filename

    print(f"Downloading: {filename}")

    response = requests.get(
        url,
        timeout=120
    )

    response.raise_for_status()

    # Preserve original JSON without modifying it.
    output_file.write_bytes(response.content)

    print(f"Saved: {output_file}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true", help="replace existing output files")
    args = ap.parse_args()
    out = ROOT / "data/raw/indicgenbench"
    if out.exists() and any(out.rglob("*.json*")) and not args.overwrite:
        raise SystemExit(f"{out} already contains data; pass --overwrite to replace it")

    for task, config in TASKS.items():

        for language in config["languages"]:

            for split in config["splits"]:

                filename = (
                    f"{config['prefix']}-{language}_{split}.json"
                    if task == "crosssum_in"
                    else f"{config['prefix']}_{language}_{split}.json"
                )

                download_file(task, filename)


if __name__ == "__main__":
    main()
