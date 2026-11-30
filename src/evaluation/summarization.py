import argparse
from pathlib import Path

from tqdm import tqdm

from evaluation.common import (
    load_records,
    save_json,
    save_jsonl,
)
from models.load_model import load_model, generate_text


LANGUAGE_NAMES = {
    "hi": "Hindi",
    "bn": "Bengali",
}


def lcs_length(a, b):
    """
    Length of the longest common subsequence.
    Uses O(len(a) * len(b)) time and O(len(b)) memory.
    """
    if len(a) < len(b):
        a, b = b, a

    previous = [0] * (len(b) + 1)

    for token_a in a:
        current = [0] * (len(b) + 1)

        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(
                    previous[j],
                    current[j - 1],
                )

        previous = current

    return previous[-1]


def rouge_l_f1(prediction, reference):
    """
    Whitespace-token ROUGE-L F1.
    This is a simple, transparent baseline implementation.
    """
    pred_tokens = prediction.strip().split()
    ref_tokens = reference.strip().split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    lcs = lcs_length(pred_tokens, ref_tokens)

    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def main():
    parser = argparse.ArgumentParser()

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
        f"crosssum_english-{args.language}_{args.split}.json"
    )

    path = (
        Path(args.root)
        / "crosssum_in"
        / filename
    )

    records = load_records(path)

    if args.limit:
        records = records[:args.limit]

    model, tokenizer, device = load_model()

    saved_rows = []
    total_rouge = 0.0

    for index, record in enumerate(
        tqdm(records, desc=f"CrossSum-{args.language}")
    ):
        article = record["text"]
        reference = record["summary"]

        language_name = LANGUAGE_NAMES[args.language]

        prompt = f"""
Summarize the following English article in {language_name}.

Requirements:
- Preserve the important facts.
- Do not introduce information that is not in the article.
- Keep the summary concise.
- Return only the summary in {language_name}.

Article:
{article}

Summary:
""".strip()

        prediction = generate_text(
            model,
            tokenizer,
            device,
            prompt,
            max_new_tokens=160,
            max_input_tokens=2048,
        )

        score = rouge_l_f1(
            prediction,
            reference,
        )

        total_rouge += score

        saved_rows.append({
            "id": record.get("id", index),
            "language": args.language,
            "article": article,
            "reference": reference,
            "prediction": prediction,
            "rouge_l_f1": score,
        })

    count = len(saved_rows)

    if count == 0:
        raise ValueError("No summarization examples were evaluated.")

    metrics = {
        "task": "crosssum",
        "language": args.language,
        "split": args.split,
        "num_examples": count,
        "rouge_l_f1": total_rouge / count,
        "tokenization": "whitespace",
    }

    output_name = (
        f"crosssum_{args.language}_{args.split}"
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
