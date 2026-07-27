from collections.abc import Iterable

from torch import nn

from training.training_constants import (
    UNEXPECTED_TRAINABLE_PARAMETERS_ERROR,
)


def validate_only_injection_parameters_are_trainable(
    model: nn.Module,
    injection_parameters: Iterable[nn.Parameter],
) -> None:
    injection_parameter_identifiers = {
        id(parameter) for parameter in injection_parameters
    }
    unexpected_parameter_names = [
        parameter_name
        for parameter_name, parameter in model.named_parameters()
        if (
            parameter.requires_grad
            and id(parameter) not in injection_parameter_identifiers
        )
    ]

    if unexpected_parameter_names:
        formatted_parameter_names = ", ".join(
            unexpected_parameter_names
        )
        raise RuntimeError(
            UNEXPECTED_TRAINABLE_PARAMETERS_ERROR.format(
                parameter_names=formatted_parameter_names,
            )
        )
