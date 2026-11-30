import argparse
from pathlib import Path


from tqdm import tqdm

from evaluation.common import (
    load_records,
    extract_qa_fields,
    normalize_answer,
    save_json,
    save_jsonl,
)
from models.load_model import load_model, generate_text


LANGUAGE_NAMES = {
    "hi": "Hindi",
    "bn": "Bengali",
}


def build_qa_prompt(context, question, language):
    if language == "hi":
        instruction = (
            "नीचे दिए गए गद्यांश के आधार पर प्रश्न का "
            "संक्षिप्त और सटीक उत्तर हिंदी में दें। "
            "यदि उत्तर गद्यांश में उपलब्ध नहीं है, "
            "तो उत्तर न गढ़ें।"
        )

    elif language == "bn":
        instruction = (
            "নিচের অনুচ্ছেদের ভিত্তিতে প্রশ্নটির "
            "সংক্ষিপ্ত ও সঠিক উত্তর বাংলায় দিন। "
            "অনুচ্ছেদে উত্তর না থাকলে উত্তর বানিয়ে বলবেন না।"
        )

    else:
        instruction = (
            "Answer the question using only the passage. "
            "Give a short answer. Do not invent information."
        )

    return f"""
{instruction}

Passage:
{context}

Question:
{question}

Answer:
""".strip()


def token_f1(prediction, reference):
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()

    if not pred_tokens and not ref_tokens:
        return 1.0

    if not pred_tokens or not ref_tokens:
        return 0.0

    common = {}

    for token in pred_tokens:
        common[token] = common.get(token, 0) + 1

    overlap = 0

    for token in ref_tokens:
        if common.get(token, 0) > 0:
            overlap += 1
            common[token] -= 1

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    return (
        2 * precision * recall
        / (precision + recall)
    )


def score_prediction(prediction, references):
    normalized_prediction = normalize_answer(prediction)

    exact_match = max(
        float(
            normalized_prediction == normalize_answer(reference)
        )
        for reference in references
    )

    f1 = max(
        token_f1(prediction, reference)
        for reference in references
    )

    return exact_match, f1


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        required=True,
        choices=["xquad", "xorqa"],
    )

    parser.add_argument(
        "--language",
        required=True,
        choices=["hi", "bn"],
    )

    parser.add_argument(
        "--split",
        default="dev",
        choices=["dev", "test"],
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--root",
        default="data/raw/indicgenbench",
    )

    args = parser.parse_args()

    filename = (
        f"{args.task}_{args.language}_{args.split}.json"
    )

    path = Path(args.root) / f"{args.task}_in" / filename

    records = load_records(path)

    if args.limit:
        records = records[:args.limit]

    model, tokenizer, device = load_model()

    saved_rows = []
    total_em = 0.0
    total_f1 = 0.0

    for index, record in enumerate(
        tqdm(records, desc=f"{args.task}-{args.language}")
    ):
        context, question, references = extract_qa_fields(record)

        prompt = build_qa_prompt(
            context,
            question,
            args.language,
        )

        prediction = generate_text(
            model,
            tokenizer,
            device,
            prompt,
            max_new_tokens=96,
            max_input_tokens=2048,
        )

        em, f1 = score_prediction(
            prediction,
            references,
        )

        total_em += em
        total_f1 += f1

        saved_rows.append({
            "id": record.get("id", index),
            "task": args.task,
            "language": args.language,
            "context": context,
            "question": question,
            "references": references,
            "prediction": prediction,
            "exact_match": em,
            "f1": f1,
        })

    count = len(saved_rows)

    if count == 0:
        raise ValueError("No QA examples were evaluated.")

    metrics = {
        "task": args.task,
        "language": args.language,
        "split": args.split,
        "num_examples": count,
        "exact_match": total_em / count,
        "token_f1": total_f1 / count,
    }

    output_name = (
        f"{args.task}_{args.language}_{args.split}"
    )

    save_jsonl(
        saved_rows,
        f"results/phase3/predictions/{output_name}.jsonl",
    )

    save_json(
        metrics,
        f"results/phase3/metrics/{output_name}.json",
    )

    print(metrics)


if __name__ == "__main__":
    main()
