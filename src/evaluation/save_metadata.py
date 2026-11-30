import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

from models.load_model import load_model


def main():
    model, tokenizer, device = load_model()

    metadata = {
        "project": "BhashaProbe",
        "phase": 3,
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "model_id": model.config.name_or_path,
        "model_commit_hash": getattr(
            model.config,
            "_commit_hash",
            None,
        ),

        "tokenizer_name": tokenizer.name_or_path,
        "tokenizer_commit_hash": tokenizer.init_kwargs.get(
            "_commit_hash"
        ),

        "device": device,
        "dtype": str(model.dtype),

        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "transformers_version": transformers.__version__,

        "generation": {
            "do_sample": False,
            "enable_thinking": False,
            "translation_max_new_tokens": 256,
            "qa_max_new_tokens": 96,
            "summarization_max_new_tokens": 160,
        },

        "prompt_protocol": "BhashaProbe Phase 3 initial prompts",
    }

    output_path = Path(
        "results/phase3/logs/run_metadata.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()