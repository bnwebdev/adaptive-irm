from collections.abc import Mapping
from pathlib import Path
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    MODEL,
    PROFILE,
    PROVIDER,
    WEIGHTS_PATH,
)
from configuration.model_spec import ModelSpec


def parse_model_spec(raw_model: Any) -> ModelSpec:
    if not isinstance(raw_model, Mapping):
        raise ConfigurationError(f"{MODEL} must be a mapping")

    provider = raw_model.get(PROVIDER)
    if not isinstance(provider, str) or not provider.strip():
        raise ConfigurationError(f"{MODEL}.{PROVIDER} must be a non-empty string")

    profile = raw_model.get(PROFILE)
    if not isinstance(profile, str) or not profile.strip():
        raise ConfigurationError(f"{MODEL}.{PROFILE} must be a non-empty string")

    raw_weights_path = raw_model.get(WEIGHTS_PATH)
    if raw_weights_path is not None and (
        not isinstance(raw_weights_path, str) or not raw_weights_path.strip()
    ):
        raise ConfigurationError(
            f"{MODEL}.{WEIGHTS_PATH} must be a non-empty path string or null"
        )

    weights_path = Path(raw_weights_path) if raw_weights_path is not None else None
    return ModelSpec(
        provider=provider.strip(),
        profile=profile.strip(),
        weights_path=weights_path,
    )
