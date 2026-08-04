from collections.abc import Sequence

from configuration import ConfigurationError
from configuration import GenerationRequest
from configuration import InferenceSpec
from configuration import validate_context_signals
from model_factory import ModelVariant


def resolve_generation_requests(
    inference_spec: InferenceSpec,
    command_prompts: Sequence[str] | None,
    command_signal_vectors: Sequence[str] | None,
    signal_dimension: int,
    variant: ModelVariant | str,
) -> tuple[GenerationRequest, ...]:
    if command_signal_vectors and not command_prompts:
        raise ValueError("--signals requires at least one --prompt")

    if command_prompts:
        if variant == ModelVariant.BASE and command_signal_vectors:
            raise ValueError("Base inference does not accept --signals")
        if signal_dimension == 0 and command_signal_vectors:
            raise ValueError(
                "Zero-signal inference does not accept --signals"
            )
        if (
            signal_dimension > 0
            and variant != ModelVariant.BASE
            and len(command_signal_vectors or ()) != len(command_prompts)
        ):
            raise ValueError(
                "Adaptive command-line inference requires one --signals "
                "value for every --prompt; received "
                f"{len(command_prompts)} prompts and "
                f"{len(command_signal_vectors or ())} signal vectors"
            )

        resolved_requests = []
        for request_index, prompt in enumerate(command_prompts):
            if signal_dimension == 0 or variant == ModelVariant.BASE:
                context_signals = ()
            else:
                raw_signal_vector = command_signal_vectors[request_index]
                try:
                    numeric_values = tuple(
                        float(raw_value.strip())
                        for raw_value in raw_signal_vector.split(",")
                    )
                except ValueError as error:
                    raise ConfigurationError(
                        f"CLI request {request_index} --signals must contain "
                        "comma-separated numeric values"
                    ) from error
                context_signals = validate_context_signals(
                    numeric_values,
                    expected_dimension=signal_dimension,
                    location=f"CLI request {request_index} --signals",
                )
            resolved_requests.append(
                GenerationRequest(
                    prompt=prompt,
                    context_signals=context_signals,
                )
            )
        return tuple(resolved_requests)

    configured_requests = (
        inference_spec.requests
        if inference_spec.requests
        else tuple(
            GenerationRequest(prompt=prompt)
            for prompt in inference_spec.prompts
        )
    )
    if variant == ModelVariant.BASE:
        for request_index, request in enumerate(configured_requests):
            if request.context_signals:
                raise ValueError(
                    f"Base inference request {request_index} must not "
                    "contain context signals"
                )
    return configured_requests
