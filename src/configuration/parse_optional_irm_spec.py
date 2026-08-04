from collections.abc import Mapping
from pathlib import Path
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    CHECKPOINT_PATH,
    IRM,
    REGULARIZE_LOSS,
    SIGNAL_DIMENSION,
    SIZE_MODIFIER,
    SOURCE_LAYER,
    TARGET_LAYERS,
)
from configuration.irm_spec import IRMSpec


def parse_optional_irm_spec(raw_irm: Any) -> IRMSpec | None:
    if raw_irm is None:
        return None
    if not isinstance(raw_irm, Mapping):
        raise ConfigurationError(f"{IRM} must be a mapping or null")

    source_layer = raw_irm.get(SOURCE_LAYER)
    if (
        not isinstance(source_layer, int)
        or isinstance(source_layer, bool)
        or source_layer < 0
    ):
        raise ConfigurationError(f"{IRM}.{SOURCE_LAYER} must be a non-negative integer")

    target_layers = raw_irm.get(TARGET_LAYERS)
    if not isinstance(target_layers, list) or not target_layers:
        raise ConfigurationError(
            f"{IRM}.{TARGET_LAYERS} must be a non-empty list of integers"
        )
    if any(
        not isinstance(layer, int) or isinstance(layer, bool)
        for layer in target_layers
    ):
        raise ConfigurationError(
            f"{IRM}.{TARGET_LAYERS} must contain only integers"
        )
    if any(layer < 0 for layer in target_layers):
        raise ConfigurationError(
            f"{IRM}.{TARGET_LAYERS} must contain only non-negative integers"
        )
    if len(set(target_layers)) != len(target_layers):
        raise ConfigurationError(
            f"{IRM}.{TARGET_LAYERS} must not contain duplicates"
        )

    size_modifier = raw_irm.get(SIZE_MODIFIER, 3)
    if (
        not isinstance(size_modifier, int)
        or isinstance(size_modifier, bool)
        or size_modifier <= 0
    ):
        raise ConfigurationError(f"{IRM}.{SIZE_MODIFIER} must be a positive integer")

    regularize_loss = raw_irm.get(REGULARIZE_LOSS, False)
    if not isinstance(regularize_loss, bool):
        raise ConfigurationError(f"{IRM}.{REGULARIZE_LOSS} must be a boolean")

    signal_dimension = raw_irm.get(SIGNAL_DIMENSION, 0)
    if (
        not isinstance(signal_dimension, int)
        or isinstance(signal_dimension, bool)
        or signal_dimension < 0
    ):
        raise ConfigurationError(
            f"{IRM}.{SIGNAL_DIMENSION} must be a non-negative integer"
        )

    raw_checkpoint_path = raw_irm.get(CHECKPOINT_PATH)
    if raw_checkpoint_path is not None and (
        not isinstance(raw_checkpoint_path, str) or not raw_checkpoint_path.strip()
    ):
        raise ConfigurationError(
            f"{IRM}.{CHECKPOINT_PATH} must be a non-empty path string or null"
        )

    checkpoint_path = (
        Path(raw_checkpoint_path) if raw_checkpoint_path is not None else None
    )
    return IRMSpec(
        source_layer=source_layer,
        target_layers=tuple(target_layers),
        size_modifier=size_modifier,
        regularize_loss=regularize_loss,
        checkpoint_path=checkpoint_path,
        signal_dimension=signal_dimension,
    )
