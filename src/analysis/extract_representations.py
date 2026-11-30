import argparse
import datetime as dt
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from evaluation.common import load_records
from models.load_model import load_model


LANGUAGES = ["en", "hi", "bn"]

LOGGER = logging.getLogger(__name__)


def _first_nonfinite(tensor):
    """Return the first bad tensor coordinate and value, or ``None``."""
    invalid = ~torch.isfinite(tensor)
    if not bool(invalid.any().item()):
        return None
    coordinate = tuple(int(x) for x in invalid.nonzero(as_tuple=False)[0].tolist())
    return coordinate, tensor[coordinate].item()


def assert_finite_tensor(tensor, *, language, example_index, layer_index, stage):
    bad = _first_nonfinite(tensor)
    if bad is not None:
        coordinate, value = bad
        raise FloatingPointError(
            f"Non-finite {stage}: language={language}, example_index={example_index}, "
            f"layer_index={layer_index}, tensor_coordinate={coordinate}, value={value!r}. "
            "Extraction was stopped; no invalid representation will be saved."
        )


def mean_pool(hidden_state, attention_mask):
    """
    hidden_state:
        [batch, sequence_length, hidden_dimension]

    attention_mask:
        [batch, sequence_length]
    """
    # The model can run in FP16 on MPS, but summing up to ``max_length`` FP16
    # activations can overflow before the subsequent division.  Accumulate the
    # statistic in FP32 for every language; this does not alter model precision.
    hidden_for_pooling = hidden_state.float()
    mask = attention_mask.unsqueeze(-1).to(hidden_for_pooling.dtype)
    summed = (hidden_for_pooling * mask).sum(dim=1)

    counts = mask.sum(dim=1)
    if bool((counts <= 0).any().item()):
        raise ValueError("Attention-mask mean pooling received an all-padding sequence.")

    return summed / counts


@torch.inference_mode()
def extract_language_representations(
    model,
    tokenizer,
    device,
    texts,
    language,
    max_length=256,
):
    all_examples = []

    for example_index, text in enumerate(tqdm(texts, desc=f"Extracting {language}")):
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )

        pooled_layers = []

        for layer_index, hidden_state in enumerate(output.hidden_states):
            assert_finite_tensor(
                hidden_state, language=language, example_index=example_index,
                layer_index=layer_index, stage="model hidden state",
            )
            pooled = mean_pool(
                hidden_state,
                attention_mask,
            )

            assert_finite_tensor(
                pooled, language=language, example_index=example_index,
                layer_index=layer_index, stage="pooled representation",
            )
            pooled_layers.append(pooled.squeeze(0).float().cpu().numpy())

        # [number_of_hidden_states, hidden_dimension]
        example_representation = np.stack(
            pooled_layers,
            axis=0,
        )

        if not np.isfinite(example_representation).all():
            raise FloatingPointError(
                f"Non-finite serialized representation: language={language}, "
                f"example_index={example_index}."
            )
        all_examples.append(example_representation)

        del output
        del input_ids
        del attention_mask

    # [number_of_examples, number_of_hidden_states, hidden_dimension]
    return np.stack(all_examples, axis=0)


def backup_existing_results(output_dir):
    """Copy existing Phase 4 representations before a regeneration."""
    existing = [output_dir / f"{language}_representations.npy" for language in LANGUAGES]
    existing += [output_dir / "metadata.json"]
    present = [path for path in existing if path.exists()]
    if not present:
        return None
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = output_dir.parent / "backups" / f"representations_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)
    for path in present:
        shutil.copy2(path, backup_dir / path.name)
    LOGGER.info("Backed up existing representations to %s", backup_dir)
    return backup_dir


def parse_dtype(value):
    choices = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    try:
        return choices[value]
    except KeyError as error:
        raise argparse.ArgumentTypeError(
            f"Unsupported dtype {value!r}; choose one of {', '.join(choices)}."
        ) from error


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="results/phase4/representations/aligned_examples.jsonl",
    )
    parser.add_argument(
        "--dtype", type=parse_dtype, default=torch.float16,
        help="One dtype for all languages (default: float16; pooling accumulates in float32).",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
    )

    args = parser.parse_args()

    records = load_records(args.input)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    model, tokenizer, device = load_model(dtype=args.dtype)

    print("Model:", model.config.name_or_path)
    print("Device:", device)
    print("Hidden layers:", model.config.num_hidden_layers)
    print("Hidden size:", model.config.hidden_size)

    metadata = {
        "model": model.config.name_or_path,
        "model_revision": getattr(
            model.config,
            "_commit_hash",
            None,
        ),
        "device": device,
        "backend": "mps" if device == "mps" else device,
        "model_dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "num_hidden_layers": model.config.num_hidden_layers,
        "hidden_size": model.config.hidden_size,
        "number_of_examples": len(records),
        "max_length": args.max_length,
        "pooling": "attention-mask mean pooling",
        "input": args.input,
        "extraction_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    output_dir = Path(
        "results/phase4/representations"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    staging_dir = output_dir / ".staging_representations"
    if staging_dir.exists():
        raise FileExistsError(
            f"Refusing to reuse existing staging directory: {staging_dir}. "
            "Inspect or remove it before a new extraction."
        )
    staging_dir.mkdir()

    for language in LANGUAGES:
        texts = [
            row[language]
            for row in records
        ]

        representations = extract_language_representations(
            model,
            tokenizer,
            device,
            texts,
            language=language,
            max_length=args.max_length,
        )

        output_path = staging_dir / f"{language}_representations.npy"

        np.save(
            output_path,
            representations,
        )

        print(
            f"{language}: {representations.shape}"
        )

    # All three languages have now passed validation.  Back up the prior
    # complete result immediately before atomically replacing individual files.
    backup_dir = backup_existing_results(output_dir)
    if backup_dir is not None:
        metadata["replaced_results_backup"] = str(backup_dir)

    metadata_path = staging_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
        )
    for path in staging_dir.iterdir():
        path.replace(output_dir / path.name)
    staging_dir.rmdir()

    print("Representation extraction complete.")


if __name__ == "__main__":
    main()
