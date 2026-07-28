from collections.abc import Collection

from checkpoints.checkpoint_constants import (
    INJECTION_HANDLE_REQUIRED_ERROR,
    LEGACY_LAYER_IRM_KEY_PREFIX,
    LEGACY_LAYER_IRM_KEY_SEGMENT,
)
from model_factory import ModelVariant


def validate_loaded_checkpoint_keys(
    variant: ModelVariant,
    missing_keys: Collection[str],
    unexpected_keys: Collection[str],
    injection_state_key_prefix: str | None,
    allow_base_checkpoint_for_irm: bool = False,
) -> None:
    if (
        variant == ModelVariant.IRM
        and injection_state_key_prefix is None
    ):
        raise ValueError(INJECTION_HANDLE_REQUIRED_ERROR)

    invalid_missing_keys = set(missing_keys)
    if (
        variant == ModelVariant.IRM
        and allow_base_checkpoint_for_irm
    ):
        invalid_missing_keys = {
            state_key
            for state_key in missing_keys
            if not state_key.startswith(
                injection_state_key_prefix
            )
        }

    allowed_unexpected_keys = set()
    if variant == ModelVariant.IRM:
        allowed_unexpected_keys = {
            state_key
            for state_key in unexpected_keys
            if state_key.startswith(
                LEGACY_LAYER_IRM_KEY_PREFIX
            )
            and LEGACY_LAYER_IRM_KEY_SEGMENT in state_key
        }

    invalid_unexpected_keys = (
        set(unexpected_keys) - allowed_unexpected_keys
    )
    if not invalid_missing_keys and not invalid_unexpected_keys:
        return

    problems = []
    if invalid_missing_keys:
        problems.append(
            "missing keys: "
            + ", ".join(sorted(invalid_missing_keys))
        )
    if invalid_unexpected_keys:
        problems.append(
            "unexpected keys: "
            + ", ".join(sorted(invalid_unexpected_keys))
        )

    raise ValueError(
        f"{variant.value.upper()} checkpoint does not match the "
        "resolved model: "
        + "; ".join(problems)
    )
