from pathlib import Path

import torch

from checkpoints.find_injection_state_key_prefix import (
    find_injection_state_key_prefix,
)
from checkpoints.validate_checkpoint_for_variant import (
    validate_checkpoint_for_variant,
)
from checkpoints.validate_loaded_checkpoint_keys import (
    validate_loaded_checkpoint_keys,
)
from model_factory import ModelBundle


class CheckpointIO:
    def load(
        self,
        model_bundle: ModelBundle,
        checkpoint_path: Path,
        allow_base_checkpoint_for_irm: bool = False,
    ) -> None:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )
        state_dictionary = checkpoint.get(
            "state_dict",
            checkpoint,
        )
        injection_state_key_prefix = (
            find_injection_state_key_prefix(model_bundle)
        )

        validate_checkpoint_for_variant(
            state_dictionary,
            model_bundle.variant,
            injection_state_key_prefix,
            allow_base_checkpoint_for_irm=(
                allow_base_checkpoint_for_irm
            ),
        )

        missing_keys, unexpected_keys = (
            model_bundle.model.load_state_dict(
                state_dictionary,
                strict=False,
            )
        )

        validate_loaded_checkpoint_keys(
            model_bundle.variant,
            missing_keys,
            unexpected_keys,
            injection_state_key_prefix,
            allow_base_checkpoint_for_irm=(
                allow_base_checkpoint_for_irm
            ),
        )

    def save(
        self,
        model_bundle: ModelBundle,
        checkpoint_path: Path,
    ) -> None:
        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        torch.save(
            {
                "state_dict": model_bundle.model.state_dict(),
            },
            checkpoint_path,
        )
