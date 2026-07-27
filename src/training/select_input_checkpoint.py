from pathlib import Path

from configuration import IRMSpec
from configuration import ModelSpec


def select_input_checkpoint(
    model_spec: ModelSpec,
    irm_spec: IRMSpec,
) -> Path | None:
    if irm_spec.checkpoint_path is not None:
        return irm_spec.checkpoint_path

    return model_spec.weights_path
