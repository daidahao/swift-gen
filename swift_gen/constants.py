from pathlib import Path

from transformers import Qwen2ForCausalLM as CodeModel
from transformers import Qwen2Tokenizer as CodeTokenizer

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = ROOT_DIR / ".cache"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
FINAL_DIR = CHECKPOINTS_DIR / "final"

IGNORE_TOKEN_ID = -100
SYSTEM_MESSAGE = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

__all__ = [
    "DATA_DIR",
    "CACHE_DIR",
    "CHECKPOINTS_DIR",
    "FINAL_DIR",
    "CodeModel",
    "CodeTokenizer",
    "IGNORE_TOKEN_ID",
    "SYSTEM_MESSAGE",
]
