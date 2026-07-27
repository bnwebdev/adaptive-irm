from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from configuration.configuration_error import ConfigurationError


def load_yaml_mapping(document_path: Path) -> Mapping[str, Any]:
    try:
        raw_document = yaml.safe_load(document_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigurationError(
            f"invalid YAML in configuration file {document_path}: {error}"
        ) from error

    if not isinstance(raw_document, Mapping):
        raise ConfigurationError(
            f"YAML document at {document_path} must be a mapping"
        )

    return raw_document
