"""Audit Samanantar training data for exact overlap with evaluation data.

This is deliberately an *exact* audit: it normalizes Unicode (NFC) and
whitespace, then compares SHA-256 hashes of the normalized English text.  It
does not find paraphrases, fuzzy matches, or semantically equivalent examples.

By default the script writes a non-destructive, filtered copy of every
Samanantar ``train.jsonl`` that contains an overlap.  Point the training
pipeline at ``reports/data_quality/leakage/filtered_training`` (or use
``--apply-exclusions`` after reviewing the report) so leaked examples cannot
enter the final training set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[2]

# This is intentionally conservative.  It is used only to compare a
# sentence-level Samanantar source with sentences inside long-form evaluation
# documents; the original full document is also hashed and retained in output.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])(?:[\"'”’\)\]\u00bb]+)?\s+")


@dataclass(frozen=True)
class TextItem:
    """One English evaluation text, with enough provenance for review."""

    text: str
    dataset: str
    source_file: str
    record_index: int
    field: str
    unit: str
    record_id: str | None = None


def normalize_text(text: str) -> str:
    """Normalize only Unicode composition and whitespace for exact matching."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def text_hash(normalized_text: str) -> str:
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number} is not a JSON object")
                yield line_number, value


def read_examples(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("examples"), list):
        raise ValueError(f"{path} does not contain an examples list")
    return payload["examples"]


def split_document_into_sentences(text: str) -> Iterator[str]:
    """Yield useful sentence candidates from a long English source document.

    The full document remains a separate comparison unit.  This lightweight
    splitter intentionally avoids treating every field/token in a QA record as
    a source sentence; it only operates on the actual passage/article field.
    """
    for candidate in SENTENCE_BOUNDARY.split(text):
        candidate = normalize_text(candidate)
        if candidate:
            yield candidate


def index_samanantar_train(
    train_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[Path, list[dict[str, Any]]]]:
    """Index English sources from prepared Samanantar *training* splits only."""
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    records_by_file: dict[Path, list[dict[str, Any]]] = {}
    train_files = sorted(train_root.glob("en-*/train.jsonl"))
    if not train_files:
        raise FileNotFoundError(f"No Samanantar train files found under {train_root}")

    for path in train_files:
        records = [record for _, record in read_jsonl(path)]
        records_by_file[path] = records
        for row_index, record in enumerate(records):
            source = record.get("source_text")
            if not isinstance(source, str):
                raise ValueError(f"{path}: record {row_index} has no string source_text")
            normalized = normalize_text(source)
            if normalized:
                by_hash[text_hash(normalized)].append(
                    {
                        "path": path,
                        "row_index": row_index,
                        "id": record.get("id"),
                        "source_text": source,
                        "normalized_source_text": normalized,
                    }
                )
    return by_hash, records_by_file


def flores_items(flores_root: Path) -> Iterator[TextItem]:
    """Read English sentence sources from every downloaded FLORES devtest file."""
    for path in sorted(flores_root.glob("en-*/devtest.jsonl")):
        for line_number, row in read_jsonl(path):
            source = row.get("sentence_eng_Latn")
            if isinstance(source, str) and normalize_text(source):
                yield TextItem(
                    source, "FLORES-200", str(path.relative_to(ROOT)), line_number,
                    "sentence_eng_Latn", "sentence", str(row.get("id")),
                )


def indicgenbench_items(indic_root: Path, notes: list[str]) -> Iterator[TextItem]:
    """Extract only genuine English source material from IndicGenBench files."""
    # CrossSum's `text` is an English source article, not a sentence pair.
    # Keep its full-document hash and sentence candidates for cross-granularity
    # comparison with sentence-level Samanantar training examples.
    for path in sorted((indic_root / "crosssum_in").glob("*.json")):
        for index, example in enumerate(read_examples(path)):
            source = example.get("text")
            if isinstance(source, str) and normalize_text(source):
                record_id = str(example.get("source_url", "")) or None
                yield TextItem(source, "IndicGenBench/CrossSum", str(path.relative_to(ROOT)), index,
                               "text", "document", record_id)
                for sentence_index, sentence in enumerate(split_document_into_sentences(source)):
                    yield TextItem(sentence, "IndicGenBench/CrossSum", str(path.relative_to(ROOT)), index,
                                   f"text.sentence[{sentence_index}]", "sentence", record_id)

    # XorQA's passages are English source contexts.  oracle_question is English
    # when supplied, while `question` is a target-language question and is not
    # a valid English source for this audit.
    for path in sorted((indic_root / "xorqa_in").glob("*.json")):
        for index, example in enumerate(read_examples(path)):
            record_id = str(example.get("title", "")) or None
            context = example.get("context")
            if isinstance(context, str) and normalize_text(context):
                yield TextItem(context, "IndicGenBench/XorQA", str(path.relative_to(ROOT)), index,
                               "context", "passage", record_id)
                for sentence_index, sentence in enumerate(split_document_into_sentences(context)):
                    yield TextItem(sentence, "IndicGenBench/XorQA", str(path.relative_to(ROOT)), index,
                                   f"context.sentence[{sentence_index}]", "sentence", record_id)
            oracle_question = example.get("oracle_question")
            if isinstance(oracle_question, str) and normalize_text(oracle_question):
                yield TextItem(oracle_question, "IndicGenBench/XorQA", str(path.relative_to(ROOT)), index,
                               "oracle_question", "question", record_id)

    xquad_files = sorted((indic_root / "xquad_in").glob("*.json"))
    if xquad_files:
        notes.append(
            "XQuAD files were inspected but not hash-compared: their local "
            "context/question fields are Hindi or Bengali translations, not English source passages."
        )


def write_jsonl(path: Path, rows: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def copy_filtered_training(
    records_by_file: dict[Path, list[dict[str, Any]]],
    exclusions: dict[Path, set[int]],
    train_root: Path,
    output_root: Path,
    apply_exclusions: bool,
) -> list[str]:
    """Write safe filtered copies, optionally replacing reviewed train files."""
    written: list[str] = []
    for source_path, records in records_by_file.items():
        excluded_rows = exclusions.get(source_path, set())
        if not excluded_rows:
            continue
        filtered = [row for index, row in enumerate(records) if index not in excluded_rows]
        relative = source_path.relative_to(train_root)
        destination = output_root / relative
        write_jsonl(destination, filtered)
        written.append(str(destination.relative_to(ROOT)))
        if apply_exclusions:
            backup = source_path.with_suffix(source_path.suffix + ".pre_leakage_audit")
            if not backup.exists():
                shutil.copy2(source_path, backup)
            shutil.copy2(destination, source_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samanantar-train-dir", type=Path,
                        default=ROOT / "data/processed/translation/samanantar")
    parser.add_argument("--flores-dir", type=Path, default=ROOT / "data/raw/flores200")
    parser.add_argument("--indicgenbench-dir", type=Path, default=ROOT / "data/raw/indicgenbench")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/data_quality/leakage")
    parser.add_argument("--apply-exclusions", action="store_true",
                        help="Replace affected train.jsonl files after saving .pre_leakage_audit backups.")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    train_by_hash, records_by_file = index_samanantar_train(args.samanantar_train_dir.resolve())
    notes: list[str] = []
    evaluation_items = list(flores_items(args.flores_dir.resolve()))
    evaluation_items.extend(indicgenbench_items(args.indicgenbench_dir.resolve(), notes))

    overlaps: list[dict[str, Any]] = []
    exclusions: dict[Path, set[int]] = defaultdict(set)
    seen_matches: set[tuple[Path, int, str, str, int, str]] = set()
    for item in evaluation_items:
        normalized = normalize_text(item.text)
        if not normalized:
            continue
        digest = text_hash(normalized)
        for training in train_by_hash.get(digest, []):
            key = (training["path"], training["row_index"], item.dataset,
                   item.source_file, item.record_index, item.field)
            if key in seen_matches:
                continue
            seen_matches.add(key)
            exclusions[training["path"]].add(training["row_index"])
            overlaps.append({
                "hash": digest,
                "normalized_text": normalized,
                "samanantar": {
                    "file": str(training["path"].relative_to(ROOT)),
                    "row_index": training["row_index"], "id": training["id"],
                    "source_text": training["source_text"],
                },
                "evaluation": {
                    "dataset": item.dataset, "file": item.source_file,
                    "record_index": item.record_index, "record_id": item.record_id,
                    "field": item.field, "unit": item.unit, "source_text": item.text,
                },
            })

    write_jsonl(output_dir / "overlaps.jsonl", overlaps)
    exclusion_rows = [
        {"file": str(path.relative_to(ROOT)), "row_index": row_index,
         "id": records_by_file[path][row_index].get("id"), "reason": "exact_evaluation_overlap"}
        for path in sorted(exclusions) for row_index in sorted(exclusions[path])
    ]
    write_jsonl(output_dir / "excluded_samanantar_training.jsonl", exclusion_rows)
    filtered_files = copy_filtered_training(
        records_by_file, exclusions, args.samanantar_train_dir.resolve(),
        output_dir / "filtered_training", args.apply_exclusions,
    )

    counts = Counter(match["evaluation"]["dataset"] for match in overlaps)
    summary = {
        "method": "SHA-256 of NFC- and whitespace-normalized exact English text",
        "limitation": "Does not detect paraphrases, near-duplicates, or semantic equivalence.",
        "samanantar_training_files": len(records_by_file),
        "samanantar_training_examples": sum(len(rows) for rows in records_by_file.values()),
        "evaluation_text_units_compared": len(evaluation_items),
        "overlap_records": len(overlaps),
        "unique_samanantar_examples_to_exclude": len(exclusion_rows),
        "overlaps_by_evaluation_dataset": dict(sorted(counts.items())),
        "filtered_training_files": filtered_files,
        "applied_exclusions_to_original_training_files": args.apply_exclusions,
        "notes": notes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Manual-review examples: {output_dir / 'overlaps.jsonl'}")
    print(f"Exclusion manifest: {output_dir / 'excluded_samanantar_training.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
