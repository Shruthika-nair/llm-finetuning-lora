# LLM Fine-Tuning with LoRA (PEFT)

Fine-tune a language model using **LoRA** (Low-Rank Adaptation) from Hugging Face's PEFT library. This project demonstrates parameter-efficient fine-tuning of `distilgpt2` on the [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) instruction dataset.

## Overview

Traditional full fine-tuning updates every parameter in a model, which is expensive and memory-intensive. LoRA drastically reduces trainable parameters by injecting low-rank decomposition matrices into transformer layers — enabling fine-tuning on consumer hardware.

**Key highlights:**
- Only **~0.5%** of parameters are trained (LoRA adapters)
- Works on a single GPU or even CPU (with `distilgpt2`)
- Trained on instruction-following data (Alpaca format)
- Includes a Gradio web UI for interactive inference

## Project Structure

```
├── config.py              # Hyperparameters and model settings
├── data/
│   └── prepare_data.py    # Dataset loading and preprocessing
├── finetune.py            # Training script with LoRA/PEFT
├── inference.py           # Load adapter and generate text
├── app.py                 # Gradio demo interface
└── requirements.txt
```

## Setup

```bash
# Clone the repo
git clone https://github.com/Shruthika-nair/llm-finetuning-lora.git
cd llm-finetuning-lora

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Prepare Data

```bash
python -m data.prepare_data
```

Downloads and formats the Alpaca dataset. Configured to use 5,000 samples by default (adjustable in `config.py`).

### 2. Fine-Tune

```bash
python finetune.py
```

Trains the model with LoRA adapters. The adapter weights are saved to `./output/lora-adapter/`. Training logs and checkpoints go to `./output/`.

### 3. Run Inference

```bash
python inference.py
```

Loads the base model + LoRA adapter and runs sample prompts.

### 4. Launch Demo UI

```bash
python app.py
```

Opens a Gradio interface at `http://localhost:7860` where you can enter instructions and generate responses interactively.

## Configuration

All hyperparameters are centralized in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_NAME` | `distilgpt2` | Base model from Hugging Face |
| `LORA_R` | 16 | LoRA rank |
| `LORA_ALPHA` | 32 | LoRA scaling factor |
| `NUM_EPOCHS` | 3 | Training epochs |
| `BATCH_SIZE` | 4 | Per-device batch size |
| `MAX_SAMPLES` | 5000 | Training samples to use |
| `LEARNING_RATE` | 2e-4 | Optimizer learning rate |

## How LoRA Works

LoRA freezes the pre-trained model weights and injects trainable rank decomposition matrices into each transformer layer. Instead of updating a weight matrix **W** directly, LoRA learns two small matrices **A** and **B** such that the update is **W + BA**, where **B** ∈ R^(d×r) and **A** ∈ R^(r×k) with rank r << min(d,k).

This means:
- The original model weights stay frozen
- Only the small adapter matrices are trained
- At inference time, adapters can be merged back into the base model with zero overhead

## Tech Stack

- **[Transformers](https://huggingface.co/docs/transformers)** — Model loading and training
- **[PEFT](https://huggingface.co/docs/peft)** — LoRA implementation
- **[Datasets](https://huggingface.co/docs/datasets)** — Dataset management
- **[Accelerate](https://huggingface.co/docs/accelerate)** — Hardware acceleration
- **[Gradio](https://gradio.app/)** — Web UI for demos

## License

MIT
