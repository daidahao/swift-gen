import json
import logging
from pathlib import Path
from typing import Any, Literal, Sequence

from torch.utils.data import DataLoader, Dataset

from swift_gen.constants import IGNORE_TOKEN_ID, SYSTEM_MESSAGE, CodeTokenizer

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)


class GeneratedWriter:
    """Utility class to write generated outputs to a file."""

    def __init__(self, items: list[dict[str, Any]], output_path: Path):
        self.items = items
        self.output_path = output_path
        self.open_file()

    def open_file(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.output_path.open("w", encoding="utf-8")
        logger.info(f"Opened {self.output_path} for writing generated outputs.")

    def write(self, generated_texts: list[str]):
        # Write each generated text corresponding to the items
        for item, text in zip(self.items, generated_texts):
            item["generation"] = text
            json_str = json.dumps(item, ensure_ascii=False)
            self.file.write(f"{json_str}\n")
        self.file.flush()

        # Remove written items
        self.items = self.items[len(generated_texts) :]

        # Close the file if all items are written
        if len(self.items) == 0:
            self.close_file()

    def close_file(self):
        self.file.close()
        logger.info(f"Closed {self.output_path}.")

    @property
    def is_closed(self) -> bool:
        return self.file.closed


class SupervisedDataset(Dataset):
    """A simple Dataset wrapper for supervised fine-tuning."""

    def __init__(
        self,
        file_path: Path,
        mode: Literal["train", "val", "test"] = "train",
        split_ratio: float = 0.8,
    ):
        """Initialize the dataset from a JSONL file.

        Note: We do not perform tokenization here since the tokenizer is applied
        during the data collator step.

        Args:
            file_path (Path): Path to the JSONL file.
        """
        super().__init__()
        self.file_path = file_path
        self.mode = mode
        self.split_ratio = split_ratio

        # Load data
        self.items = self.load_items()

        # Separate instructions and outputs
        self.instructions = []
        self.outputs = []
        for item in self.items:
            self.instructions.append(item["instruction"].strip())
            if self.mode in ["train", "val"]:
                self.outputs.append(item["output"].strip())
        logger.info(f"Loaded {len(self.instructions)} examples from {file_path}.")

    def load_items(self) -> list[dict[str, Any]]:
        items = []
        with self.file_path.open("r", encoding="utf-8") as f:
            for line in f:
                items.append(json.loads(line))

        # Split the dataset into train and val sets
        if self.mode in ["train", "val"]:
            split_index = int(len(items) * self.split_ratio)
            if self.mode == "train":
                items = items[:split_index]
            else:
                items = items[split_index:]
        return items

    def __len__(self):
        return len(self.instructions)

    def __getitem__(self, idx):
        if self.mode in ["train", "val"]:
            return {
                "instruction": self.instructions[idx],
                "output": self.outputs[idx],
            }
        return {"instruction": self.instructions[idx]}

    def create_data_loader(
        self,
        data_collator: "DataCollator",
        batch_size: int,
        shuffle: bool = False,
    ):
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=data_collator,
        )

    def create_writer(self, output_path: Path) -> GeneratedWriter:
        return GeneratedWriter(self.items, output_path)


class DataCollator:
    """Data collator that dynamically tokenizes and pads the inputs."""

    def __init__(self, tokenizer: CodeTokenizer):
        self.tokenizer = tokenizer

    def tokenize(
        self,
        texts: list[str],
        padding_side: str = "right",
        ignore_padding_tokens: bool = False,
    ):
        results = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            padding_side=padding_side,
            return_tensors="pt",
            return_length=True,
        )
        input_ids = results.input_ids.clone()
        for i, length in enumerate(results.length):
            # Ignore padding tokens in the labels if specified
            if ignore_padding_tokens:
                input_ids[i, length:] = IGNORE_TOKEN_ID
        attention_mask = results.attention_mask

        return input_ids, attention_mask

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
        # Apply chat template and tokenize instructions
        instructions = [item["instruction"] for item in batch]
        messages = self.apply_chat_template(instructions)
        input_ids, attention_mask = self.tokenize(messages, padding_side="left")

        if "output" not in batch[0]:
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }

        # Tokenize outputs (chat template is not needed here)
        outputs = [item["output"] for item in batch]
        labels, _ = self.tokenize(outputs, ignore_padding_tokens=True)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
