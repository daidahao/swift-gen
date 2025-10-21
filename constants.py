from pathlib import Path

ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = ROOT_DIR / ".cache"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
FINAL_DIR = CHECKPOINTS_DIR / "final"

IGNORE_TOKEN_ID = -100
SYSTEM_MESSAGE = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
