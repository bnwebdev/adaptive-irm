from collections.abc import Mapping
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import MODEL, OUTPUT


def validate_configuration_root(raw_configuration: Any) -> None:
    if not isinstance(raw_configuration, Mapping):
        raise ConfigurationError("configuration root must be a mapping")

    for required_section in (MODEL, OUTPUT):
        if required_section not in raw_configuration:
            raise ConfigurationError(
                f"missing required configuration section: {required_section}"
            )
