import argparse
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF
from tqdm import tqdm

from evaluation.common import (
    load_records,
    find_language_text,
    save_jsonl,
    save_json,
)
from models.load_model import load_model, generate_text


LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
}


def build_prompt(source_text, source_lang, target_lang):
    source_name = LANGUAGE_NAMES[source_lang]
    target_name = LANGUAGE_NAMES[target_lang]

    return f"""
Translate the following text from {source_name} into {target_name}.

Requirements:
- Preserve the original meaning.
- Do not add explanations.
- Do not summarize.
- Return only the translation.

Text:
{source_text}

Translation:
""".strip()


def evaluate_direction(
    model,
    tokenizer,
    device,
    records,
    source_lang,
    target_lang,
    limit,
):
    predictions = []
    references = []
    saved_rows = []

    if limit:
        records = records[:limit]

    for index, row in enumerate(
        tqdm(records, desc=f"{source_lang}->{target_lang}")
    ):
        source_text = find_language_text(row, source_lang)
        reference = find_language_text(row, target_lang)

        prompt = build_prompt(
            source_text,
            source_lang,
            target_lang,
        )

        prediction = generate_text(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt,
            max_new_tokens=256,
            max_input_tokens=2048,
        )

        predictions.append(prediction)
        references.append(reference)

        saved_rows.append({
            "id": row.get("id", index),
            "source_language": source_lang,
            "target_language": target_lang,
            "source": source_text,
            "reference": reference,
            "prediction": prediction,
        })

    bleu_metric = BLEU()
    bleu = bleu_metric.corpus_score(
        predictions,
        [references],
    )

    chrf_metric = CHRF(word_order=2)
    chrf = chrf_metric.corpus_score(
        predictions,
        [references],
    )

    metrics = {
        "source_language": source_lang,
        "target_language": target_lang,
        "num_examples": len(predictions),
        "sacrebleu": bleu.score,
        "chrf++": chrf.score,
        "bleu_signature": str(bleu_metric.get_signature()),
        "chrf_signature": str(chrf_metric.get_signature()),
    }
    return metrics, saved_rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="data/raw/flores200",
    )

    parser.add_argument(
        "--split",
        default="dev",
        choices=["dev", "devtest"],
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    model, tokenizer, device = load_model()

    directions = [
        ("en", "hi", "en-hi"),
        ("hi", "en", "en-hi"),
        ("en", "bn", "en-bn"),
        ("bn", "en", "en-bn"),
    ]

    all_metrics = []

    for source_lang, target_lang, pair in directions:
        path = (
            Path(args.root)
            / pair
            / f"{args.split}.jsonl"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        records = load_records(path)

        metrics, predictions = evaluate_direction(
            model,
            tokenizer,
            device,
            records,
            source_lang,
            target_lang,
            args.limit,
        )

        all_metrics.append(metrics)

        output_name = f"{source_lang}-{target_lang}"

        save_jsonl(
            predictions,
            f"results/phase3/predictions/translation_{output_name}_{args.split}.jsonl",
        )

        print("\n", metrics)

    save_json(
        all_metrics,
        f"results/phase3/metrics/translation_{args.split}.json",
    )


if __name__ == "__main__":
    main()