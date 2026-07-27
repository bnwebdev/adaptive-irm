from collections.abc import Mapping
from pathlib import Path
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    BATCH_SIZE,
    DATA,
    DIRECTORY,
    NAME,
    NUM_WORKERS,
)
from configuration.data_spec import DataSpec


def parse_optional_data_spec(raw_data: Any) -> DataSpec | None:
    if raw_data is None:
        return None
    if not isinstance(raw_data, Mapping):
        raise ConfigurationError(f"{DATA} must be a mapping or null")

    directory = raw_data.get(DIRECTORY)
    if not isinstance(directory, str) or not directory.strip():
        raise ConfigurationError(f"{DATA}.{DIRECTORY} must be a non-empty path string")

    name = raw_data.get(NAME)
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError(f"{DATA}.{NAME} must be a non-empty string")

    batch_size = raw_data.get(BATCH_SIZE, 8)
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ConfigurationError(f"{DATA}.{BATCH_SIZE} must be a positive integer")

    number_of_workers = raw_data.get(NUM_WORKERS, 1)
    if (
        not isinstance(number_of_workers, int)
        or isinstance(number_of_workers, bool)
        or number_of_workers < 0
    ):
        raise ConfigurationError(
            f"{DATA}.{NUM_WORKERS} must be a non-negative integer"
        )

    return DataSpec(
        directory=Path(directory),
        name=name.strip(),
        batch_size=batch_size,
        num_workers=number_of_workers,
    )
