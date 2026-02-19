"""Fine-tune an LLM using LoRA/PEFT."""

import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

import config
from data.prepare_data import load_and_prepare_dataset, tokenize_dataset


def setup_model_and_tokenizer():
    """Load base model and tokenizer, apply LoRA configuration."""
    print(f"Loading model: {config.MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.float32,
        device_map="auto",
    )

    # Configure LoRA
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def train():
    """Run the fine-tuning pipeline."""
    model, tokenizer = setup_model_and_tokenizer()

    # Prepare dataset
    dataset = load_and_prepare_dataset(tokenizer)
    tokenized_dataset = tokenize_dataset(dataset, tokenizer)

    # Split into train/eval
    split = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.OUTPUT_DIR,
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=config.WARMUP_STEPS,
        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        save_total_limit=2,
        evaluation_strategy="steps",
        eval_steps=config.SAVE_STEPS,
        load_best_model_at_end=True,
        report_to="none",
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=False,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    # Save the LoRA adapter
    print(f"Saving LoRA adapter to {config.ADAPTER_DIR}")
    model.save_pretrained(config.ADAPTER_DIR)
    tokenizer.save_pretrained(config.ADAPTER_DIR)

    print("Training complete!")
    return model, tokenizer


if __name__ == "__main__":
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    train()
