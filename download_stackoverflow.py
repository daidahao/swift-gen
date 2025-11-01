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

import json
import logging
from pathlib import Path
from typing import Union

import pandas as pd
import typer
from datasets import Dataset, load_dataset
from tqdm import tqdm
from typer_config.decorators import use_yaml_config
from typing_extensions import Annotated

from swift_gen.constants import CACHE_DIR, STACKOVERFLOW_DATA_DIR

app = typer.Typer(pretty_exceptions_enable=False)

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)


def filter_by_language(
    dataset: Dataset,
    language: str = "swift",
    post_type_id: Union[int, None] = 1,
    with_accepted_answer: bool = True,
    batch_size: int = 2048,
    num_proc: int = 16,
) -> Dataset:
    """Filter dataset by programming language."""

    def filter_function(batch: dict[str, list]) -> list[bool]:
        results = [
            any(t.lower().startswith(language) for t in tags)
            if tags is not None
            else False
            for tags in batch["Tags"]
        ]
        if post_type_id is not None:
            results = [
                r and (ptid == post_type_id)
                for r, ptid in zip(results, batch["PostTypeId"])
            ]
        if with_accepted_answer:
            results = [
                r and (aid is not None)
                for r, aid in zip(results, batch["AcceptedAnswerId"])
            ]
        return results

    filtered_dataset = dataset.filter(
        filter_function,
        batched=True,
        batch_size=batch_size,
        num_proc=num_proc,
    )
    return filtered_dataset


def filter_by_ids(
    dataset: Dataset,
    ids: set[int],
    batch_size: int = 2048,
    num_proc: int = 16,
) -> Dataset:
    """Filter dataset by a set of Ids."""

    def filter_function(batch: dict[str, list]) -> list[bool]:
        results = [id_ in ids for id_ in batch["Id"]]
        return results

    filtered_dataset = dataset.filter(
        filter_function,
        batched=True,
        batch_size=batch_size,
        num_proc=num_proc,
    )
    return filtered_dataset


def convert_to_list(
    df: pd.DataFrame,
) -> list[dict[str, str]]:
    """Convert DataFrame to list of dictionaries with 'instruction' and 'output'."""
    items = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Converting to list"):
        instruction = row["Body_question"]
        output = row["Body_answer"]
        items.append(
            {
                "instruction": instruction,
                "output": output,
            }
        )
    return items


@app.command()
@use_yaml_config()
def main(
    repository: Annotated[
        str, typer.Option(help="Dataset repository name")
    ] = "mikex86/stackoverflow-posts",
    output_dir: Annotated[
        str, typer.Option(help="Output directory for downloaded data")
    ] = str(STACKOVERFLOW_DATA_DIR),
    cache_dir: Annotated[str, typer.Option(help="Cache directory for datasets")] = str(
        CACHE_DIR
    ),
    language: Annotated[
        str, typer.Option(help="Programming language to filter by")
    ] = "swift",
    batch_size: Annotated[int, typer.Option(help="Batch size for filtering")] = 2048,
    num_proc: Annotated[
        int, typer.Option(help="Number of processes for filtering")
    ] = 16,
):
    """Download dataset from the Hugging Face repository, filter by programming
    language, retrieve question-answer pairs, and save to output directory.
    Defaults to mikex86/stackoverflow-posts dataset.
    """
    # Load dataset from Hugging Face repository
    dataset: Dataset = load_dataset(
        repository,
        cache_dir=cache_dir,
        split="train",
    )  # pyright: ignore[reportAssignmentType]
    logger.info(f"Loaded dataset size: {len(dataset)}")

    # Filter dataset for Swift programming language
    language = language.lower()
    question_dataset = filter_by_language(
        dataset,
        language=language,
        batch_size=batch_size,
        num_proc=num_proc,
    )
    logger.info(
        f"Question dataset (Language: {language}) size: {len(question_dataset)}"
    )

    # Filter dataset to only include accepted answers
    accepted_answer_ids = set(question_dataset["AcceptedAnswerId"])
    answer_dataset = filter_by_ids(
        dataset,
        ids=accepted_answer_ids,
        batch_size=batch_size,
        num_proc=num_proc,
    )
    logger.info(f"Answer dataset size: {len(answer_dataset)}")

    # Combine question and answer datasets
    question_df = question_dataset.to_pandas()
    answer_df = answer_dataset.to_pandas()
    combined_df = question_df.merge(
        answer_df,
        left_on="AcceptedAnswerId",
        right_on="Id",
        suffixes=("_question", "_answer"),
    )
    logger.info(f"Combined dataset size: {len(combined_df)}")

    # Save combined dataset to output directory
    csv_path = Path(output_dir) / f"{language}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(csv_path, index=False)
    logger.info(f"Saved combined dataset to: {csv_path}")

    # Convert to JSONL
    items = convert_to_list(combined_df)
    jsonl_path = Path(output_dir) / f"{language}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for item in tqdm(items, desc="Writing JSONL"):
            f.write(f"{json.dumps(item, ensure_ascii=False)}\n")
    logger.info(f"Saved JSONL dataset to: {jsonl_path}")


if __name__ == "__main__":
    app()
