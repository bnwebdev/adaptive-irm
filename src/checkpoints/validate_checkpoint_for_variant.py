from collections.abc import Mapping
from typing import Any

from checkpoints.checkpoint_constants import (
    INJECTION_HANDLE_REQUIRED_ERROR,
    IRM_STATE_KEY_PATH_SEGMENT,
)
from model_factory import ModelVariant


def validate_checkpoint_for_variant(
    state_dictionary: Mapping[str, Any],
    variant: ModelVariant,
    injection_state_key_prefix: str | None,
    allow_base_checkpoint_for_irm: bool = False,
) -> None:
    if variant == ModelVariant.IRM:
        if injection_state_key_prefix is None:
            raise ValueError(INJECTION_HANDLE_REQUIRED_ERROR)
        has_injection_state = any(
            state_key.startswith(injection_state_key_prefix)
            for state_key in state_dictionary
        )
        if (
            not has_injection_state
            and not allow_base_checkpoint_for_irm
        ):
            raise ValueError(
                "IRM checkpoint must contain at least one state key "
                "beginning with "
                f"'{injection_state_key_prefix}'"
            )

    has_irm_path_segment = any(
        IRM_STATE_KEY_PATH_SEGMENT in state_key.split(".")
        for state_key in state_dictionary
    )
    if variant == ModelVariant.BASE and has_irm_path_segment:
        raise ValueError(
            "Base checkpoint must not contain IRM state keys"
        )
