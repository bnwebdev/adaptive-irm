from collections.abc import Mapping
from pathlib import Path
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    CONSOLE,
    ENABLE_IRM_LOGGING,
    EXPERIMENT_NAME,
    FILE,
    OUTPUT,
    ROOT_DIRECTORY,
)
from configuration.output_spec import OutputSpec


def parse_output_spec(raw_output: Any) -> OutputSpec:
    if not isinstance(raw_output, Mapping):
        raise ConfigurationError(f"{OUTPUT} must be a mapping")

    root_directory = raw_output.get(ROOT_DIRECTORY)
    if not isinstance(root_directory, str) or not root_directory.strip():
        raise ConfigurationError(
            f"{OUTPUT}.{ROOT_DIRECTORY} must be a non-empty path string"
        )

    experiment_name = raw_output.get(EXPERIMENT_NAME)
    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ConfigurationError(
            f"{OUTPUT}.{EXPERIMENT_NAME} must be a non-empty string"
        )

    enable_irm_logging = raw_output.get(ENABLE_IRM_LOGGING, False)
    if not isinstance(enable_irm_logging, bool):
        raise ConfigurationError(
            f"{OUTPUT}.{ENABLE_IRM_LOGGING} must be a boolean"
        )

    console = raw_output.get(CONSOLE, True)
    if not isinstance(console, bool):
        raise ConfigurationError(
            f"{OUTPUT}.{CONSOLE} must be a boolean"
        )

    raw_file_path = raw_output.get(FILE)
    if raw_file_path is not None and (
        not isinstance(raw_file_path, str)
        or not raw_file_path.strip()
    ):
        raise ConfigurationError(
            f"{OUTPUT}.{FILE} must be a non-empty path string or null"
        )
    if not console and raw_file_path is None:
        raise ConfigurationError(
            f"{OUTPUT} must enable {CONSOLE} or configure {FILE}"
        )

    return OutputSpec(
        root_directory=Path(root_directory),
        experiment_name=experiment_name.strip(),
        enable_irm_logging=enable_irm_logging,
        console=console,
        file_path=(
            Path(raw_file_path)
            if raw_file_path is not None
            else None
        ),
    )
