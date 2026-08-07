from collections.abc import Mapping
from pathlib import Path
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    DO_SAMPLE,
    DATASET_PATH,
    INFERENCE,
    MAX_NEW_TOKENS,
    PROMPT,
    PROMPTS,
    REQUESTS,
    REPETITION_PENALTY,
    SIGNALS,
    TEMPERATURE,
    TOP_P,
)
from configuration.generation_request import GenerationRequest
from configuration.inference_spec import InferenceSpec
from configuration.validate_context_signals import validate_context_signals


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

    configured_input_keys = tuple(
        input_key
        for input_key in (PROMPTS, REQUESTS, DATASET_PATH)
        if input_key in raw_inference
    )
    if len(configured_input_keys) > 1:
        raise ConfigurationError(
            f"{INFERENCE}.{PROMPTS}, {INFERENCE}.{REQUESTS}, and "
            f"{INFERENCE}.{DATASET_PATH} are mutually exclusive"
        )

    raw_dataset_path = raw_inference.get(DATASET_PATH)
    if raw_dataset_path is not None and (
        not isinstance(raw_dataset_path, str)
        or not raw_dataset_path.strip()
    ):
        raise ConfigurationError(
            f"{INFERENCE}.{DATASET_PATH} must be a non-empty path string or null"
        )

    prompts = raw_inference.get(PROMPTS, [])
    if not isinstance(prompts, list) or any(
        not isinstance(prompt, str) for prompt in prompts
    ):
        raise ConfigurationError(
            f"{INFERENCE}.{PROMPTS} must be a list of strings"
        )

    raw_requests = raw_inference.get(REQUESTS, [])
    if not isinstance(raw_requests, list):
        raise ConfigurationError(f"{INFERENCE}.{REQUESTS} must be a list")
    requests = []
    for request_index, raw_request in enumerate(raw_requests):
        request_location = f"{INFERENCE}.{REQUESTS}[{request_index}]"
        if not isinstance(raw_request, Mapping):
            raise ConfigurationError(f"{request_location} must be a mapping")
        prompt = raw_request.get(PROMPT)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfigurationError(
                f"{request_location}.{PROMPT} must be a non-empty string"
            )
        if SIGNALS not in raw_request:
            raise ConfigurationError(f"{request_location}.{SIGNALS} is required")
        raw_signals = raw_request[SIGNALS]
        if not isinstance(raw_signals, list):
            raise ConfigurationError(
                f"{request_location}.{SIGNALS} must be a list"
            )
        context_signals = validate_context_signals(
            raw_signals,
            expected_dimension=len(raw_signals),
            location=f"{request_location}.{SIGNALS}",
        )
        requests.append(
            GenerationRequest(prompt=prompt, context_signals=context_signals)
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
        requests=tuple(requests),
        dataset_path=(
            Path(raw_dataset_path)
            if raw_dataset_path is not None
            else None
        ),
    )
