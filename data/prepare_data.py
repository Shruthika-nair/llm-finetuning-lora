"""Dataset loading and preprocessing for fine-tuning."""

from datasets import load_dataset
from transformers import AutoTokenizer

import config


def format_alpaca_prompt(example):
    """Format Alpaca-style instruction data into a single prompt string."""
    if example.get("input", "").strip():
        prompt = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    else:
        prompt = (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return {"text": prompt}


def load_and_prepare_dataset(tokenizer=None):
    """Load dataset from Hugging Face and prepare it for training."""
    print(f"Loading dataset: {config.DATASET_NAME}")
    dataset = load_dataset(config.DATASET_NAME, split=config.DATASET_SPLIT)

    # Limit samples for faster training
    if config.MAX_SAMPLES and len(dataset) > config.MAX_SAMPLES:
        dataset = dataset.shuffle(seed=42).select(range(config.MAX_SAMPLES))
        print(f"Selected {config.MAX_SAMPLES} samples for training")

    # Format prompts
    dataset = dataset.map(format_alpaca_prompt, remove_columns=dataset.column_names)
    print(f"Dataset prepared: {len(dataset)} examples")

    return dataset


def tokenize_dataset(dataset, tokenizer):
    """Tokenize the dataset for causal language modeling."""

    def tokenize_fn(examples):
        tokens = tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.MAX_SEQ_LENGTH,
            padding="max_length",
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    return tokenized


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_and_prepare_dataset(tokenizer)
    print(f"\nSample entry:\n{dataset[0]['text'][:500]}")

    tokenized = tokenize_dataset(dataset, tokenizer)
    print(f"\nTokenized dataset: {tokenized}")
    print(f"Token IDs shape: {len(tokenized[0]['input_ids'])}")
