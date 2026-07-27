from pathlib import Path

from configuration import DataSpec
from data_preparation.find_missing_prepared_paths import (
    find_missing_prepared_paths,
)
from data_preparation.missing_prepared_dataset_error import (
    MissingPreparedDatasetError,
)


def validate_prepared_data(
    data_spec: DataSpec,
    configuration_path: Path,
) -> None:
    missing_paths = find_missing_prepared_paths(data_spec)
    if missing_paths:
        raise MissingPreparedDatasetError(
            "Prepared dataset files are missing. Run:\n"
            f"python src/tokenize_data.py {configuration_path}\n"
            f"Missing files: {missing_paths}"
        )
