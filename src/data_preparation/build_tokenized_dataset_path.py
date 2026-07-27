from pathlib import Path

from configuration import DataSpec
from data_preparation.data_constants import SUPPORTED_SPLITS
from data_preparation.data_constants import TOKENIZED_DIRECTORY_NAME


def build_tokenized_dataset_path(
    data_spec: DataSpec,
    split_name: str,
) -> Path:
    if split_name not in SUPPORTED_SPLITS:
        raise ValueError(
            f"Unsupported prepared dataset split '{split_name}'"
        )

    return (
        data_spec.directory
        / TOKENIZED_DIRECTORY_NAME
        / f"{data_spec.name}_{split_name}.pkl"
    )
