"""Load fine-tuned LoRA model and generate text."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import config


def load_model(adapter_path=None):
    """Load the base model with LoRA adapter weights."""
    adapter_path = adapter_path or config.ADAPTER_DIR

    print(f"Loading base model: {config.MODEL_NAME}")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.float32,
        device_map="auto",
    )

    print(f"Loading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()  # Merge for faster inference
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def generate(prompt, model, tokenizer, max_new_tokens=None):
    """Generate text given a prompt."""
    formatted = f"### Instruction:\n{prompt}\n\n### Response:\n"

    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            top_k=config.TOP_K,
            repetition_penalty=config.REPETITION_PENALTY,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the response part
    if "### Response:" in response:
        response = response.split("### Response:")[-1].strip()

    return response


if __name__ == "__main__":
    model, tokenizer = load_model()

    prompts = [
        "Explain the concept of machine learning in simple terms.",
        "Write a Python function that checks if a number is prime.",
        "What are the benefits of regular exercise?",
    ]

    for prompt in prompts:
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt}")
        print(f"{'='*60}")
        response = generate(prompt, model, tokenizer)
        print(f"Response: {response}")
