from collections.abc import Mapping
from typing import Any

from checkpoints.checkpoint_constants import IRM_STATE_KEY_PREFIX
from model_factory import ModelVariant


def validate_checkpoint_for_variant(
    state_dictionary: Mapping[str, Any],
    variant: ModelVariant,
    allow_base_checkpoint_for_irm: bool = False,
) -> None:
    has_irm_state = any(
        state_key.startswith(IRM_STATE_KEY_PREFIX)
        for state_key in state_dictionary
    )

    if (
        variant == ModelVariant.IRM
        and not has_irm_state
        and not allow_base_checkpoint_for_irm
    ):
        raise ValueError(
            "IRM checkpoint must contain at least one state key "
            f"beginning with '{IRM_STATE_KEY_PREFIX}'"
        )

    if variant == ModelVariant.BASE and has_irm_state:
        raise ValueError(
            "Base checkpoint must not contain IRM state keys"
        )
