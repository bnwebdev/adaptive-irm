from collections.abc import Collection

from checkpoints.checkpoint_constants import (
    LEGACY_LAYER_IRM_KEY_SEGMENT,
)
from model_factory import ModelVariant


def validate_loaded_checkpoint_keys(
    variant: ModelVariant,
    missing_keys: Collection[str],
    unexpected_keys: Collection[str],
) -> None:
    allowed_unexpected_keys = set()
    if variant == ModelVariant.IRM:
        allowed_unexpected_keys = {
            state_key
            for state_key in unexpected_keys
            if state_key.startswith("model.layers.")
            and LEGACY_LAYER_IRM_KEY_SEGMENT in state_key
        }

    invalid_unexpected_keys = (
        set(unexpected_keys) - allowed_unexpected_keys
    )
    if not missing_keys and not invalid_unexpected_keys:
        return

    problems = []
    if missing_keys:
        problems.append(
            "missing keys: " + ", ".join(sorted(missing_keys))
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
