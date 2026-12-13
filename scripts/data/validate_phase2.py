"""Phase 2 data audit of the raw and processed Samanantar and FLORES files;
writes reports/data_quality/phase2_audit.json.
"""
import argparse
import json
import re
import unicodedata

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"

errors = []
reports = []


def read_jsonl(path):

    records = []

    with path.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, 1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as e:
                errors.append(
                    f"{path}: line {line_number}: {e}"
                )

    return records


def script_ratio(text, start, end):

    letters = [
        c for c in text
        if unicodedata.category(c).startswith("L")
    ]

    if not letters:
        return 0.0

    matching = sum(
        1 for c in letters
        if start <= ord(c) <= end
    )

    return matching / len(letters)


def audit_samanantar():

    for lang in ["hi", "bn"]:

        pair = f"en-{lang}"

        source_by_split = {}

        for split in ["train", "validation", "test"]:

            path = (
                PROCESSED / "translation/samanantar"
                / pair / f"{split}.jsonl"
            )

            if not path.exists():
                errors.append(f"Missing: {path}")
                continue

            records = read_jsonl(path)

            sources = set()

            for row in records:

                src = row["source_text"]
                tgt = row["target_text"]

                if not src or not tgt:
                    errors.append(
                        f"Empty text in {path}"
                    )

                sources.add(src.casefold())

            source_by_split[split] = sources

            if lang == "hi":
                ratio = sum(
                    script_ratio(
                        r["target_text"],
                        0x0900,
                        0x097F
                    )
                    for r in records
                ) / max(len(records), 1)

            else:
                ratio = sum(
                    script_ratio(
                        r["target_text"],
                        0x0980,
                        0x09FF
                    )
                    for r in records
                ) / max(len(records), 1)

            reports.append({
                "dataset": pair,
                "split": split,
                "rows": len(records),
                "mean_target_script_ratio": round(
                    ratio, 4
                )
            })

        # Verify no source leakage across splits.
        split_names = list(source_by_split)

        for i, split_a in enumerate(split_names):

            for split_b in split_names[i + 1:]:

                overlap = (
                    source_by_split[split_a]
                    & source_by_split[split_b]
                )

                if overlap:
                    errors.append(
                        f"Source leakage: {pair}: "
                        f"{split_a} vs {split_b}: "
                        f"{len(overlap)} sources"
                    )


def audit_flores():

    for pair in ["en-hi", "en-bn"]:

        for split in ["dev", "devtest"]:

            path = RAW / "flores200" / pair / f"{split}.jsonl"

            if not path.exists():
                errors.append(f"Missing: {path}")
                continue

            records = read_jsonl(path)

            reports.append({
                "dataset": f"FLORES-200/{pair}",
                "split": split,
                "rows": len(records)
            })


def audit_indicgenbench():

    base = RAW / "indicgenbench"

    for task in ["crosssum_in", "xquad_in", "xorqa_in"]:

        files = list((base / task).glob("*.json"))

        if not files:
            errors.append(
                f"No files found for {task}"
            )

        for path in files:

            try:

                with path.open(
                    "r",
                    encoding="utf-8"
                ) as f:

                    data = json.load(f)

                examples = data.get("examples", [])

                if not examples:
                    errors.append(
                        f"No examples in {path}"
                    )

                reports.append({
                    "dataset": f"IndicGenBench/{task}",
                    "file": path.name,
                    "rows": len(examples),
                    "canary_present": "canary" in data
                })

            except Exception as e:
                errors.append(
                    f"Invalid JSON: {path}: {e}"
                )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()

    audit_samanantar()
    audit_flores()
    audit_indicgenbench()

    report_dir = ROOT / "reports/data_quality"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_file = report_dir / "phase2_audit.json"

    report_file.write_text(
        json.dumps(
            reports,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nDATASET AUDIT RESULTS")

    for report in reports:
        print(report)

    print("\nERRORS:", len(errors))

    for error in errors:
        print("ERROR:", error)

    if errors:
        raise SystemExit(1)

    print("\nAll structural checks passed!")


if __name__ == "__main__":
    main()
