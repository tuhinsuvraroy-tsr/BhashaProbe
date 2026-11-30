import json
import os
import re
import unicodedata
from pathlib import Path


def load_records(path):
    """
    Supports:
    - JSONL files
    - JSON files containing a list
    - IndicGenBench JSON files with an 'examples' list
    """
    path = Path(path)

    if path.suffix == ".jsonl":
        records = []

        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL at {path}:{line_number}"
                    ) from exc

        return records

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict) and "examples" in data:
        return data["examples"]

    raise ValueError(
        f"Unsupported JSON structure in {path}. "
        "Expected a list or an object with an 'examples' key."
    )


def save_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )


def first_present(record, keys):
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]

    return None


def find_language_text(record, language_code):
    """
    Finds a language-specific field in a FLORES row.
    Handles common forms such as:
    sentence_eng_Latn
    eng_Latn
    sentence_hin_Deva
    hin_Deva
    """
    markers = {
        "en": ["eng_Latn", "english", "eng"],
        "hi": ["hin_Deva", "hindi", "hin"],
        "bn": ["ben_Beng", "bengali", "ben"],
    }

    candidates = markers[language_code]

    for key, value in record.items():
        key_lower = key.lower()

        if isinstance(value, str):
            if any(marker.lower() in key_lower for marker in candidates):
                return value

    # Some dataset exports use generic src/tgt fields.
    # Those must be explicitly mapped by the user.
    raise KeyError(
        f"Could not find a field for language '{language_code}'. "
        f"Available fields: {list(record.keys())}"
    )


def normalize_answer(text):
    """
    Unicode-aware normalization.
    We intentionally do not remove English articles such as
    'a', 'an', and 'the', because this is a multilingual evaluator.
    """
    text = unicodedata.normalize("NFC", str(text))
    text = text.lower()

    chars = []

    for char in text:
        if unicodedata.category(char).startswith("P"):
            chars.append(" ")
        else:
            chars.append(char)

    text = "".join(chars)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def extract_answer_strings(value):
    """
    Converts common answer representations into a list of strings.
    Supports:
    - "answer"
    - ["answer 1", "answer 2"]
    - {"text": ["answer 1", "answer 2"]}
    - [{"text": "answer"}]
    """
    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    if isinstance(value, list):
        answers = []

        for item in value:
            answers.extend(extract_answer_strings(item))

        return answers

    if isinstance(value, dict):
        if "text" in value:
            return extract_answer_strings(value["text"])

        if "answer" in value:
            return extract_answer_strings(value["answer"])

    return []


def extract_qa_fields(record):
    """
    Supports common flat XQuAD/XorQA representations.
    Raises an error instead of silently evaluating the wrong fields.
    """
    context = first_present(
        record,
        ["context", "passage", "paragraph", "document"],
    )

    question = first_present(
        record,
        ["question", "query"],
    )

    answer_value = first_present(
        record,
        [
            "answers",
            "answer",
            "answer_text",
            "target",
            "gold_answer",
        ],
    )

    if context is None or question is None:
        raise KeyError(
            "Could not identify context/question fields. "
            f"Available fields: {list(record.keys())}"
        )

    answers = extract_answer_strings(answer_value)

    if not answers:
        raise KeyError(
            "Could not identify reference answers. "
            f"Available fields: {list(record.keys())}"
        )

    return str(context), str(question), answers