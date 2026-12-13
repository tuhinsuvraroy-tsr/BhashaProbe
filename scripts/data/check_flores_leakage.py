"""List FLORES-200 devtest English sentences that also occur, after
NFC/whitespace/case normalisation, in the English side of the Phase 2 Samanantar
training splits.  Writes reports/data_quality/flores_leakage.txt.
"""
import argparse

import json
import re
import unicodedata

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

argparse.ArgumentParser(description=__doc__).parse_args()

def normalize(text):
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# English training sentences across both language pairs.
train_sources = set()

for pair in ["en-hi", "en-bn"]:

    path = (
        ROOT / "data/processed/translation/samanantar"
        / pair / "train.jsonl"
    )

    for row in read_jsonl(path):
        train_sources.add(normalize(row["source_text"]))


# English FLORES devtest sentences.
evaluation_sources = set()

for pair in ["en-hi", "en-bn"]:

    path = (
        ROOT / "data/raw/flores200"
        / pair / "devtest.jsonl"
    )

    for row in read_jsonl(path):
        evaluation_sources.add(
            normalize(row["sentence_eng_Latn"])
        )


overlap = train_sources & evaluation_sources

print("Samanantar training sources:", len(train_sources))
print("FLORES devtest sources:", len(evaluation_sources))
print("Exact overlapping sources:", len(overlap))

report_dir = ROOT / "reports/data_quality"
report_dir.mkdir(parents=True, exist_ok=True)

with (report_dir / "flores_leakage.txt").open(
    "w", encoding="utf-8"
) as f:

    for sentence in sorted(overlap):
        f.write(sentence + "\n")

if overlap:
    print("WARNING: Inspect and exclude overlapping training sources.")
else:
    print("No exact English source overlap found.")
