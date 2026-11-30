import argparse
import math
from pathlib import Path

import torch
from tqdm import tqdm

from evaluation.common import (
    load_records,
    save_json,
)
from models.load_model import load_model


@torch.inference_mode()
def evaluate_texts(model, tokenizer, device, texts, limit):
    if limit:
        texts = texts[:limit]

    total_nll = 0.0
    total_tokens = 0
    total_chars = 0

    for text in tqdm(texts, desc="Calculating language-model loss"):
        if not text or not text.strip():
            continue

        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        sequence_length = input_ids.shape[1]

        if sequence_length < 2:
            continue

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
        )

        # Causal LM loss averages over next-token predictions.
        valid_tokens = int(attention_mask.sum().item()) - 1

        if valid_tokens <= 0:
            continue

        total_nll += float(output.loss.item()) * valid_tokens
        total_tokens += valid_tokens
        total_chars += len(text)

    if total_tokens == 0:
        raise ValueError("No valid tokens were evaluated.")

    mean_nll = total_nll / total_tokens

    return {
        "num_tokens": total_tokens,
        "num_characters": total_chars,
        "mean_nll": mean_nll,
        "perplexity": math.exp(min(mean_nll, 20)),
        "tokens_per_character": (
            total_tokens / total_chars
            if total_chars
            else None
        ),
        "characters_per_token": (
            total_chars / total_tokens
            if total_tokens
            else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="data/processed/translation/samanantar",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=200,
    )

    args = parser.parse_args()

    model, tokenizer, device = load_model()

    results = []

    for pair, target_language in [
        ("en-hi", "hi"),
        ("en-bn", "bn"),
    ]:
        path = (
            Path(args.root)
            / pair
            / "test.jsonl"
        )

        records = load_records(path)

        english_texts = [
            row.get("source_text", row.get("src"))
            for row in records
            if row.get("source_text", row.get("src"))
        ]

        target_texts = [
            row.get("target_text", row.get("tgt"))
            for row in records
            if row.get("target_text", row.get("tgt"))
        ]

        for language, texts in [
            ("en", english_texts),
            (target_language, target_texts),
        ]:
            metrics = evaluate_texts(
                model,
                tokenizer,
                device,
                texts,
                args.limit,
            )

            metrics["language"] = language
            metrics["dataset"] = pair
            results.append(metrics)

            print(language, metrics)

    save_json(
        results,
        "results/phase3/metrics/language_model_diagnostics.json",
    )


if __name__ == "__main__":
    main()
