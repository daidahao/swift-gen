import logging
from pathlib import Path

import typer
from datasets import Dataset, load_dataset
from typer_config.decorators import use_yaml_config
from typing_extensions import Annotated

from constants import CACHE_DIR, DATA_DIR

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
    ] = "Multilingual-Multimodal-NLP/McEval-Instruct",
    output_dir: Annotated[
        str, typer.Option(help="Output directory for downloaded data")
    ] = str(DATA_DIR),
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
    # Load dataset from Hugging Face repository
    dataset: Dataset = load_dataset(
        repository,
        cache_dir=cache_dir,
        split="train",
    )
    logger.info(f"Loaded dataset size: {len(dataset)}")

    # Filter dataset for Swift programming language
    language = language.lower()
    filtered_dataset = dataset.filter(lambda x: x["language"].lower() == language)
    logger.info(
        f"Filtered dataset (Language: {language}) size: {len(filtered_dataset)}"
    )

    # Convert to JSON
    output_path = Path(output_dir) / f"{language}.jsonl"
    filtered_dataset.to_json(output_path)
    logger.info(f"Saved filtered dataset to: {output_path}")


if __name__ == "__main__":
    app()
