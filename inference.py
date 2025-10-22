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

import torch
import typer
from tqdm import tqdm
from typer_config.decorators import use_yaml_config
from typing_extensions import Annotated

from swift_gen.constants import (
    CACHE_DIR,
    FINAL_DIR,
    OUTPUT_DIR,
    TEST_DATA_DIR,
    TEST_TASKS,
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
    ] = str(FINAL_DIR),
    cache_dir: Annotated[str, typer.Option(help="Cache directory for models")] = str(
        CACHE_DIR
    ),
    data_dir: Annotated[str, typer.Option(help="Directory containing test data")] = str(
        TEST_DATA_DIR
    ),
    output_dir: Annotated[
        str, typer.Option(help="Directory to save generated outputs")
    ] = str(OUTPUT_DIR),
    language: Annotated[
        str, typer.Option(help="Programming language of the test data")
    ] = "swift",
    tasks: Annotated[
        list[str],
        typer.Option(help="List of tasks to perform inference on"),
    ] = TEST_TASKS,
    max_length: Annotated[
        int, typer.Option(help="Maximum sequence length for inference")
    ] = 1024,
    per_device_eval_batch_size: Annotated[
        int, typer.Option(help="Batch size per device during evaluation")
    ] = 32,
    use_flash_attention: Annotated[
        bool, typer.Option(help="Whether to use flash attention if available")
    ] = True,
):
    """Run the inference on test data and save the generated outputs."""
    # Load model and tokenizer
    model = CodeModel.from_pretrained(
        pretrained_model_name_or_path,
        dtype="auto",
        device_map="auto",
        cache_dir=cache_dir,
    )
    model.eval()
    tokenizer: CodeTokenizer = CodeTokenizer.from_pretrained(
        pretrained_model_name_or_path,
        cache_dir=cache_dir,
        model_max_length=max_length,
        padding_side="left",
    )

    for task in tasks:
        logger.info(f"Running inference for task: {task}")

        # Load test dataset and create data loader
        data_path = Path(data_dir) / task / f"{language}.jsonl"
        test_dataset = SupervisedDataset(data_path, mode="test")
        data_collator = DataCollator(tokenizer)
        data_loader = test_dataset.create_data_loader(
            data_collator=data_collator,
            batch_size=per_device_eval_batch_size,
            shuffle=False,
        )

        # Create output writer
        output_path = Path(output_dir) / task / f"{language}.jsonl"
        generated_writer = test_dataset.create_writer(output_path)

        # Run inference and collect generated outputs
        for batch in tqdm(data_loader, desc=f"Generating {task}"):
            # Move batch to the appropriate device
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)

            # Generate outputs
            with torch.no_grad():
                generated_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_length,
                )

            # Get only the generated part
            input_len = input_ids.shape[1]
            generated_ids = [gen_ids[input_len:] for gen_ids in generated_ids]

            # Decode generated tokens to text
            generated_texts = tokenizer.batch_decode(
                generated_ids, skip_special_tokens=True
            )

            # Write generated texts to output file
            generated_writer.write(generated_texts)

        # Check if the writer is closed
        if not generated_writer.is_closed:
            raise RuntimeError(f"Writer for {output_path} is not closed.")


if __name__ == "__main__":
    app()
