from torch import nn

from model_factory import ModelBundle
from model_factory import ModelVariant
from training.training_constants import BASE_BUNDLE_ERROR
from training.training_constants import MISSING_INJECTION_ERROR
from training.training_constants import NO_TRAINABLE_PARAMETERS_ERROR
from training.validate_only_injection_parameters_are_trainable import (
    validate_only_injection_parameters_are_trainable,
)


class IRMFreezePolicy:
    def apply(
        self,
        model_bundle: ModelBundle,
    ) -> list[nn.Parameter]:
        if model_bundle.variant != ModelVariant.IRM:
            raise ValueError(BASE_BUNDLE_ERROR)

        if model_bundle.injection is None:
            raise ValueError(MISSING_INJECTION_ERROR)

        for parameter in model_bundle.model.parameters():
            parameter.requires_grad = False

        injection_parameters = list(
            model_bundle.injection.parameters()
        )
        if not injection_parameters:
            raise RuntimeError(NO_TRAINABLE_PARAMETERS_ERROR)

        for parameter in injection_parameters:
            parameter.requires_grad = True

        validate_only_injection_parameters_are_trainable(
            model_bundle.model,
            injection_parameters,
        )

        return injection_parameters
