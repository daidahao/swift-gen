from pathlib import Path

from transformers import Qwen2ForCausalLM as CodeModel
from transformers import Qwen2Tokenizer as CodeTokenizer

TEST_TASKS = [
    "generation",
    "explanation",
    "completion",
]

ROOT_DIR = Path(__file__).parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
TRAIN_DATA_DIR = DATA_DIR / "train"
TEST_DATA_DIR = DATA_DIR / "test"
STACKOVERFLOW_DATA_DIR = DATA_DIR / "stackoverflow"

# Cache directory for Hugging Face models
CACHE_DIR = ROOT_DIR / ".cache"

# Checkpoint directories
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
FINAL_DIR = CHECKPOINTS_DIR / "final"

# Output directory
OUTPUT_DIR = ROOT_DIR / "outputs"

IGNORE_TOKEN_ID = -100
SYSTEM_MESSAGE = "You are a helpful assistant."

__all__ = [
    "DATA_DIR",
    "TRAIN_DATA_DIR",
    "TEST_DATA_DIR",
    "CACHE_DIR",
    "CHECKPOINTS_DIR",
    "FINAL_DIR",
    "CodeModel",
    "CodeTokenizer",
    "IGNORE_TOKEN_ID",
    "SYSTEM_MESSAGE",
]
