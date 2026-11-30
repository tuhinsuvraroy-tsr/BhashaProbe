import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = os.getenv("BHASHAPROBE_MODEL", "Qwen/Qwen3-4B")


def choose_device():
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def load_model(dtype=None):
    """Load the model with one explicitly selected, experiment-wide dtype.

    ``dtype`` is intentionally an argument rather than an implicit autocast
    setting: representation experiments must not mix numerical precisions.
    """
    device = choose_device()

    if dtype is None and device in ("cuda", "mps"):
        dtype = torch.float16
    elif dtype is None:
        dtype = torch.float32

    if not isinstance(dtype, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype, got {dtype!r}")

    print(f"Loading model: {MODEL_ID}")
    print(f"Device: {device}")
    print(f"Dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )

    model.to(device)
    model.eval()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, device


@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    device,
    prompt,
    max_new_tokens=128,
    max_input_tokens=2048,
):
    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    input_length = inputs["input_ids"].shape[1]

    generated = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )

    generated_tokens = generated[0][input_length:]

    output = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return output.strip()
