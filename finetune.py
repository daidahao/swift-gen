#  Copyright (c) 2025, Zhihao Dai
#  SPDX-License-Identifier: Apache-2
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import logging
from pathlib import Path

import typer
from transformers import Trainer, TrainingArguments
from typer_config.decorators import use_yaml_config
from typing_extensions import Annotated

from swift_gen.constants import (
    CACHE_DIR,
    CHECKPOINTS_DIR,
    FINAL_DIR,
    TRAIN_DATA_DIR,
    CodeModel,
    CodeTokenizer,
)
from swift_gen.dataset import DataCollator, SupervisedDataset

app = typer.Typer(pretty_exceptions_enable=False)

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)


@app.command()
@use_yaml_config()
def main(
    pretrained_model_name_or_path: Annotated[
        str, typer.Option(help="Pretrained model name or path")
    ] = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    cache_dir: Annotated[str, typer.Option(help="Cache directory for models")] = str(
        CACHE_DIR
    ),
    data_dir: Annotated[
        str, typer.Option(help="Directory containing training data")
    ] = str(TRAIN_DATA_DIR),
    split_ratio: Annotated[
        float, typer.Option(help="Train/validation split ratio")
    ] = 0.8,
    language: Annotated[
        str, typer.Option(help="Programming language of the training data")
    ] = "swift",
    max_length: Annotated[
        int, typer.Option(help="Maximum sequence length for training")
    ] = 1024,
    per_device_train_batch_size: Annotated[
        int, typer.Option(help="Batch size per device during training")
    ] = 2,
    gradient_accumulation_steps: Annotated[
        int, typer.Option(help="Number of gradient accumulation steps")
    ] = 16,
    optimizer: Annotated[
        str, typer.Option(help="Optimizer to use during training")
    ] = "adamw_torch_fused",
    learning_rate: Annotated[
        float, typer.Option(help="Learning rate for training")
    ] = 1e-5,
    lr_scheduler_type: Annotated[
        str, typer.Option(help="Type of learning rate scheduler")
    ] = "cosine",
    eval_steps: Annotated[
        int, typer.Option(help="Number of steps between evaluations")
    ] = 10,
    save_steps: Annotated[
        int, typer.Option(help="Number of steps between model saves")
    ] = 10,
    save_total_limit: Annotated[
        int, typer.Option(help="Maximum number of saved checkpoints to keep")
    ] = 2,
    logging_steps: Annotated[
        int, typer.Option(help="Number of steps between logging")
    ] = 1,
    num_train_epochs: Annotated[
        int, typer.Option(help="Number of training epochs")
    ] = 3,
    warmup_steps: Annotated[int, typer.Option(help="Number of warmup steps")] = 10,
    bf16: Annotated[bool, typer.Option(help="Use bf16 precision if available")] = False,
    tf32: Annotated[bool, typer.Option(help="Use tf32 precision if available")] = False,
    report_to: Annotated[
        str, typer.Option(help="Where to report training metrics")
    ] = "none",
):
    """Fine-tune the Qwen2 model on the specified local dataset."""
    # Load model and tokenizer
    model = CodeModel.from_pretrained(
        pretrained_model_name_or_path,
        dtype="auto",
        device_map="auto",
        cache_dir=cache_dir,
        attn_implementation="sdpa",
    )
    tokenizer: CodeTokenizer = CodeTokenizer.from_pretrained(
        pretrained_model_name_or_path,
        cache_dir=cache_dir,
        model_max_length=max_length,
    )

    # Load training dataset
    data_path = Path(data_dir) / f"{language}.jsonl"
    train_dataset = SupervisedDataset(data_path, mode="train", split_ratio=split_ratio)
    eval_dataset = SupervisedDataset(data_path, mode="val", split_ratio=split_ratio)
    data_collator = DataCollator(tokenizer)

    # Set up training arguments
    training_args = TrainingArguments(
        per_device_train_batch_size=per_device_train_batch_size,
        optim=optimizer,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=warmup_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        bf16=bf16,
        tf32=tf32,
        logging_steps=logging_steps,
        output_dir=str(CHECKPOINTS_DIR),
        save_total_limit=save_total_limit,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_steps=save_steps,
        report_to=report_to,
        remove_unused_columns=False,
        load_best_model_at_end=True,
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        data_collator=data_collator,
    )

    # Start training
    trainer.train()

    # Save the final model
    trainer.save_model(str(FINAL_DIR))


if __name__ == "__main__":
    app()
