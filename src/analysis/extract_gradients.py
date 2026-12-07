import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from evaluation.common import load_records
from models.load_model import load_model


LANGUAGES = ["en", "hi", "bn"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_trainable_parameters(model):
    parameters = []

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameters.append((name, parameter))

    if not parameters:
        raise RuntimeError(
            "No trainable parameters found after LoRA injection."
        )

    return parameters


def verify_last_layer_only(parameters, last_layer):
    expected = f"layers.{last_layer}."

    invalid = [
        name
        for name, _ in parameters
        if expected not in name
    ]

    if invalid:
        raise RuntimeError(
            "LoRA was not restricted to the intended final layer.\n"
            f"Unexpected trainable parameters: {invalid[:10]}"
        )


def flatten_gradients(parameters):
    vectors = []

    for _, parameter in parameters:
        if parameter.grad is None:
            gradient = torch.zeros_like(
                parameter,
                dtype=torch.float32,
            )
        else:
            gradient = parameter.grad.detach().float()

        vectors.append(
            gradient.reshape(-1).cpu().numpy()
        )

    return np.concatenate(vectors)


def calculate_batch_gradient(
    model,
    tokenizer,
    device,
    parameters,
    texts,
    max_length,
):
    model.zero_grad(set_to_none=True)

    valid_count = 0

    for text in texts:
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        if input_ids.shape[1] < 2:
            continue

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
            use_cache=False,
            return_dict=True,
        )

        loss = output.loss

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss encountered: {loss.item()}"
            )

        loss.backward()

        valid_count += 1

        del output
        del loss
        del input_ids
        del attention_mask

    if valid_count == 0:
        raise ValueError(
            "No valid examples in this gradient batch."
        )

    # Average the accumulated gradients over examples.
    with torch.no_grad():
        for _, parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.div_(valid_count)

    vector = flatten_gradients(parameters)

    model.zero_grad(set_to_none=True)

    return vector, valid_count


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="results/phase4/representations/aligned_examples.jsonl",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=96,
    )

    parser.add_argument(
        "--rank",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    set_seed(args.seed)

    records = load_records(args.input)

    if args.limit:
        records = records[:args.limit]

    if len(records) < args.batch_size:
        raise ValueError(
            "Not enough examples for the requested batch size."
        )

    base_model, tokenizer, device = load_model()

    number_of_layers = base_model.config.num_hidden_layers
    final_layer = number_of_layers - 1

    print("Model:", base_model.config.name_or_path)
    print("Device:", device)
    print("Number of layers:", number_of_layers)
    print("Selected layer:", final_layer)

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "v_proj",
        ],
        layers_to_transform=[
            final_layer,
        ],
        layers_pattern="layers",
    )

    model = get_peft_model(
        base_model,
        lora_config,
    )

    model.eval()

    parameters = get_trainable_parameters(model)

    verify_last_layer_only(
        parameters,
        final_layer,
    )

    print("\nTrainable parameters:")
    for name, parameter in parameters:
        print(name, tuple(parameter.shape))

    print(
        "Total trainable parameters:",
        sum(p.numel() for _, p in parameters),
    )

    output_dir = Path(
        "results/phase4/gradients"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    gradient_data = {}
    metadata = {
        "model": base_model.config.name_or_path,
        "model_revision": getattr(
            base_model.config,
            "_commit_hash",
            None,
        ),
        "device": device,
        "selected_layer": final_layer,
        "target_modules": ["q_proj", "v_proj"],
        "lora_rank": args.rank,
        "lora_alpha": 2 * args.rank,
        "lora_dropout": 0.0,
        "seed": args.seed,
        "number_of_examples": len(records),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "loss": "causal language modelling next-token loss",
        "normalization": (
            "mean of per-example token-averaged losses; "
            "then mean over examples in each batch"
        ),
        "adapter_updates": 0,
    }

    for language in LANGUAGES:
        texts = [
            row[language]
            for row in records
        ]

        batch_vectors = []
        batch_counts = []

        print(f"\nCalculating gradients for {language}")

        for start in tqdm(
            range(0, len(texts), args.batch_size),
            desc=language,
        ):
            batch_texts = texts[
                start:start + args.batch_size
            ]

            vector, count = calculate_batch_gradient(
                model,
                tokenizer,
                device,
                parameters,
                batch_texts,
                args.max_length,
            )

            batch_vectors.append(vector)
            batch_counts.append(count)

        batch_matrix = np.stack(
            batch_vectors,
            axis=0,
        )

        # Weighted average of batch gradients gives the
        # example-weighted gradient across the full dataset.
        global_vector = np.average(
            batch_matrix,
            axis=0,
            weights=np.array(batch_counts),
        )

        gradient_data[language] = global_vector
        gradient_data[f"{language}_batches"] = batch_matrix

        print(
            language,
            "global gradient shape:",
            global_vector.shape,
        )

    np.savez_compressed(
        output_dir / "language_gradients.npz",
        **gradient_data,
    )

    metadata["trainable_parameter_names"] = [
        name
        for name, _ in parameters
    ]

    metadata["trainable_parameter_count"] = sum(
        parameter.numel()
        for _, parameter in parameters
    )

    metadata["number_of_gradient_batches"] = len(
        gradient_data["en_batches"]
    )

    with (
        output_dir / "gradient_metadata.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nGradient extraction complete.")
    print("Saved:", output_dir)


if __name__ == "__main__":
    main()
