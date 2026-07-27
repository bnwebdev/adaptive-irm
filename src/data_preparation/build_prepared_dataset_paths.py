from configuration import DataSpec
from data_preparation.data_constants import TOKENIZED_DIRECTORY_NAME
from data_preparation.data_constants import VALIDATION_FILE_SUFFIX
from data_preparation.prepared_dataset_paths import (
    PreparedDatasetPaths,
)


def build_prepared_dataset_paths(
    data_spec: DataSpec,
) -> PreparedDatasetPaths:
    tokenized_directory = (
        data_spec.directory / TOKENIZED_DIRECTORY_NAME
    )
    return PreparedDatasetPaths(
        train=tokenized_directory
        / f"{data_spec.name}_train.pkl",
        validation=tokenized_directory
        / f"{data_spec.name}_{VALIDATION_FILE_SUFFIX}.pkl",
        test=tokenized_directory
        / f"{data_spec.name}_test.pkl",
    )
