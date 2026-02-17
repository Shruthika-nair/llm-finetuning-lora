"""Configuration for LoRA fine-tuning."""

# Model settings
MODEL_NAME = "distilgpt2"
TOKENIZER_NAME = "distilgpt2"

# LoRA hyperparameters
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["c_attn", "c_proj"]

# Training hyperparameters
LEARNING_RATE = 2e-4
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 3
MAX_SEQ_LENGTH = 512
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10
SAVE_STEPS = 200

# Dataset
DATASET_NAME = "tatsu-lab/alpaca"
DATASET_SPLIT = "train"
MAX_SAMPLES = 5000  # Limit for faster training on small GPUs

# Output
OUTPUT_DIR = "./output"
ADAPTER_DIR = "./output/lora-adapter"

# Generation settings
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 50
REPETITION_PENALTY = 1.2
