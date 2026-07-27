from pathlib import Path

from configuration import ModelSpec


def require_base_checkpoint_path(model_spec: ModelSpec) -> Path:
    if model_spec.weights_path is None:
        raise ValueError(
            "model.weights_path is required for base checkpoint operations"
        )

    return model_spec.weights_path
