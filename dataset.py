import json
import logging
from pathlib import Path
from typing import Any, Sequence

from torch.utils.data import Dataset

from constants import IGNORE_TOKEN_ID, SYSTEM_MESSAGE, CodeTokenizer

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)


class SupervisedDataset(Dataset):
    """A simple Dataset wrapper for supervised fine-tuning."""

    def __init__(self, file_path: Path):
        """Initialize the dataset from a JSONL file.

        Note: We do not perform tokenization here since the tokenizer is applied
        during the data collator step.

        Args:
            file_path (Path): Path to the JSONL file.
        """
        super().__init__()
        self.instructions = []
        self.outputs = []
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                self.instructions.append(data["instruction"].strip())
                self.outputs.append(data["output"].strip())
        logger.info(f"Loaded {len(self.instructions)} examples from {file_path}.")

    def __len__(self):
        return len(self.instructions)

    def __getitem__(self, idx):
        return {
            "instruction": self.instructions[idx],
            "output": self.outputs[idx],
        }


class DataCollator:
    """Data collator that dynamically tokenizes and pads the inputs."""

    def __init__(self, tokenizer: CodeTokenizer):
        self.tokenizer = tokenizer

    def tokenize(self, texts: list[str], ignore_padding_tokens: bool = False):
        results = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
            return_length=True,
        )
        input_ids = results.input_ids

        # Ignore padding tokens in the labels if specified
        if ignore_padding_tokens:
            labels = input_ids.clone()
            for i, length in enumerate(results.length):
                labels[i, length:] = IGNORE_TOKEN_ID
            return labels

        return input_ids

    def apply_chat_template(self, instructions: list[str]) -> list[str]:
        def to_message(instruction: str) -> list[dict[str, str]]:
            return [
                {
                    "role": "system",
                    "content": SYSTEM_MESSAGE,
                },
                {"role": "user", "content": instruction},
            ]

        messages = list(map(to_message, instructions))
        texts = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return texts  # pyright: ignore[reportReturnType]

    def __call__(self, batch: Sequence[dict[str, str]]) -> dict[str, Any]:
        instructions = [item["instruction"] for item in batch]
        outputs = [item["output"] for item in batch]

        # Apply chat template and tokenize instructions
        messages = self.apply_chat_template(instructions)
        input_ids = self.tokenize(messages)

        # Tokenize outputs (chat template is not needed here)
        labels = self.tokenize(outputs, ignore_padding_tokens=True)

        return {
            "input_ids": input_ids,
            "labels": labels,
        }
