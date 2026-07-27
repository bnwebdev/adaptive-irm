from pathlib import Path

from configuration import DataSpec
from data_preparation.build_prepared_dataset_paths import (
    build_prepared_dataset_paths,
)


def build_tokenized_dataset_path(
    data_spec: DataSpec,
    split_name: str,
) -> Path:
    return build_prepared_dataset_paths(
        data_spec
    ).for_split(
        split_name
    )
