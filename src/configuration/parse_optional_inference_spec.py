from collections.abc import Mapping
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    DO_SAMPLE,
    INFERENCE,
    MAX_NEW_TOKENS,
    PROMPTS,
    REPETITION_PENALTY,
    TEMPERATURE,
    TOP_P,
)
from configuration.inference_spec import InferenceSpec


def parse_optional_inference_spec(raw_inference: Any) -> InferenceSpec | None:
    if raw_inference is None:
        return None
    if not isinstance(raw_inference, Mapping):
        raise ConfigurationError(f"{INFERENCE} must be a mapping or null")

    max_new_tokens = raw_inference.get(MAX_NEW_TOKENS, 100)
    if (
        not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or max_new_tokens <= 0
    ):
        raise ConfigurationError(
            f"{INFERENCE}.{MAX_NEW_TOKENS} must be a positive integer"
        )

    do_sample = raw_inference.get(DO_SAMPLE, True)
    if not isinstance(do_sample, bool):
        raise ConfigurationError(f"{INFERENCE}.{DO_SAMPLE} must be a boolean")

    temperature = raw_inference.get(TEMPERATURE)
    if temperature is not None and (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or temperature <= 0
    ):
        raise ConfigurationError(
            f"{INFERENCE}.{TEMPERATURE} must be a positive number or null"
        )

    top_p = raw_inference.get(TOP_P)
    if top_p is not None and (
        not isinstance(top_p, (int, float))
        or isinstance(top_p, bool)
        or not 0 < top_p <= 1
    ):
        raise ConfigurationError(
            f"{INFERENCE}.{TOP_P} must be greater than 0 and "
            "less than or equal to 1, or null"
        )

    repetition_penalty = raw_inference.get(REPETITION_PENALTY)
    if repetition_penalty is not None and (
        not isinstance(repetition_penalty, (int, float))
        or isinstance(repetition_penalty, bool)
        or repetition_penalty <= 0
    ):
        raise ConfigurationError(
            f"{INFERENCE}.{REPETITION_PENALTY} must be a positive number or null"
        )

    prompts = raw_inference.get(PROMPTS, [])
    if not isinstance(prompts, list) or any(
        not isinstance(prompt, str) for prompt in prompts
    ):
        raise ConfigurationError(
            f"{INFERENCE}.{PROMPTS} must be a list of strings"
        )

    return InferenceSpec(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=float(temperature) if temperature is not None else None,
        top_p=float(top_p) if top_p is not None else None,
        repetition_penalty=(
            float(repetition_penalty) if repetition_penalty is not None else None
        ),
        prompts=tuple(prompts),
    )
