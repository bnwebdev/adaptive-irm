from collections.abc import Mapping
from pathlib import Path
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    ENABLE_IRM_LOGGING,
    EXPERIMENT_NAME,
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

    return OutputSpec(
        root_directory=Path(root_directory),
        experiment_name=experiment_name.strip(),
        enable_irm_logging=enable_irm_logging,
    )
