from checkpoints.checkpoint_constants import (
    INJECTION_MODULE_REGISTRATION_ERROR,
    INJECTION_MODULE_ROOT_REGISTRATION_ERROR,
)
from model_factory import ModelBundle


def find_injection_state_key_prefix(
    model_bundle: ModelBundle,
) -> str | None:
    if model_bundle.injection is None:
        return None

    injection_module = model_bundle.injection.module
    for module_name, module in model_bundle.model.named_modules():
        if module is not injection_module:
            continue
        if not module_name:
            raise ValueError(
                INJECTION_MODULE_ROOT_REGISTRATION_ERROR
            )
        return f"{module_name}."

    raise ValueError(INJECTION_MODULE_REGISTRATION_ERROR)
