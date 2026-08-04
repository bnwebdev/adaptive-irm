from collections.abc import Mapping
from pathlib import Path
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    BATCH_SIZE,
    DATA,
    DIRECTORY,
    ENABLED,
    NAME,
    NUM_WORKERS,
    SIGNAL_COLUMNS,
    SIGNAL_STRATIFICATION,
)
from configuration.data_spec import DataSpec
from configuration.signal_stratification_spec import SignalStratificationSpec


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

    raw_signal_columns = raw_data.get(SIGNAL_COLUMNS, [])
    if not isinstance(raw_signal_columns, list) or any(
        not isinstance(column, str) or not column.strip()
        for column in raw_signal_columns
    ):
        raise ConfigurationError(
            f"{DATA}.{SIGNAL_COLUMNS} must be a list of non-empty strings"
        )
    signal_columns = tuple(column.strip() for column in raw_signal_columns)
    if len(set(signal_columns)) != len(signal_columns):
        raise ConfigurationError(
            f"{DATA}.{SIGNAL_COLUMNS} must not contain duplicates"
        )

    raw_signal_stratification = raw_data.get(SIGNAL_STRATIFICATION, {})
    if not isinstance(raw_signal_stratification, Mapping):
        raise ConfigurationError(
            f"{DATA}.{SIGNAL_STRATIFICATION} must be a mapping"
        )
    signal_stratification_enabled = raw_signal_stratification.get(ENABLED, False)
    if not isinstance(signal_stratification_enabled, bool):
        raise ConfigurationError(
            f"{DATA}.{SIGNAL_STRATIFICATION}.{ENABLED} must be a boolean"
        )

    return DataSpec(
        directory=Path(directory),
        name=name.strip(),
        batch_size=batch_size,
        num_workers=number_of_workers,
        signal_columns=signal_columns,
        signal_stratification=SignalStratificationSpec(
            enabled=signal_stratification_enabled
        ),
    )
