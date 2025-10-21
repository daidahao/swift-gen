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
from datasets import Dataset, load_dataset
from typer_config.decorators import use_yaml_config
from typing_extensions import Annotated

from swift_gen.constants import CACHE_DIR, TEST_DATA_DIR, TEST_SUBSETS

app = typer.Typer(pretty_exceptions_enable=False)

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)


@app.command()
@use_yaml_config()
def main(
    repository: Annotated[
        str, typer.Option(help="Dataset repository name")
    ] = "Multilingual-Multimodal-NLP/McEval",
    output_dir: Annotated[
        str, typer.Option(help="Output directory for downloaded data")
    ] = str(TEST_DATA_DIR),
    cache_dir: Annotated[str, typer.Option(help="Cache directory for datasets")] = str(
        CACHE_DIR
    ),
    language: Annotated[
        str, typer.Option(help="Programming language to filter by")
    ] = "swift",
):
    """Download dataset from the Hugging Face repository, filter by programming
    language, and save to output directory. Defaults to McEval-Instruct dataset.
    """
    for subset in TEST_SUBSETS:
        # Load dataset from Hugging Face repository
        dataset: Dataset = load_dataset(
            repository,
            name=subset,
            cache_dir=cache_dir,
            split="test",
        )  # pyright: ignore[reportAssignmentType]
        logger.info(f'Loaded "{subset}" subset size: {len(dataset)}')

        # Filter dataset for Swift programming language
        language = language.lower()
        filtered_dataset = dataset.filter(
            lambda x: x["task_id"].lower().startswith(language)
        )
        logger.info(
            f"Filtered subset (Language: {language}) size: {len(filtered_dataset)}"
        )

        # Convert to JSON
        output_path = Path(output_dir) / subset / f"{language}.jsonl"
        filtered_dataset.to_json(output_path)
        logger.info(f"Saved filtered subset to: {output_path}")


if __name__ == "__main__":
    app()
