from collections.abc import Sequence
from contextlib import nullcontext
from typing import Callable

import torch

from configuration import GenerationRequest
from configuration import InferenceSpec
from configuration import validate_context_signals
from inference.build_generation_result import (
    build_generation_result,
)
from inference.comparison_result import ComparisonResult
from inference.generation_result import GenerationResult
from inference.remove_none_values import remove_none_values
from model_factory import ModelBundle
from model_factory import ModelVariant


class InferenceRunner:
    def generate(
        self,
        model_bundle: ModelBundle,
        requests: Sequence[GenerationRequest],
        inference_spec: InferenceSpec,
        device: torch.device,
        progress_callback: (
            Callable[[ModelVariant, int, int], None] | None
        ) = None,
    ) -> list[GenerationResult]:
        model_bundle.model.eval()
        model_bundle.model.to(device)

        generation_arguments = remove_none_values(
            {
                "max_new_tokens": inference_spec.max_new_tokens,
                "do_sample": inference_spec.do_sample,
                "temperature": inference_spec.temperature,
                "top_p": inference_spec.top_p,
                "repetition_penalty": (
                    inference_spec.repetition_penalty
                ),
                "pad_token_id": (
                    model_bundle.tokenizer.pad_token_id
                ),
            }
        )

        injection = None
        if model_bundle.variant == ModelVariant.IRM:
            injection = model_bundle.injection
            if injection is None:
                raise ValueError(
                    "IRM generation requires an injection handle"
                )
            signal_dimension = injection.signal_dimension
        else:
            signal_dimension = 0

        results = []
        for request_index, request in enumerate(requests):
            context_signals = validate_context_signals(
                request.context_signals,
                expected_dimension=signal_dimension,
                location=f"inference request {request_index} signals",
            )
            tokenized_prompt = model_bundle.tokenizer(
                request.prompt,
                return_tensors="pt",
            ).to(device)
            prompt_token_count = tokenized_prompt["input_ids"].shape[-1]
            requested_total = (
                prompt_token_count + inference_spec.max_new_tokens
            )
            if requested_total > model_bundle.maximum_sequence_length:
                raise ValueError(
                    f"Inference prompt has {prompt_token_count} tokens and "
                    f"requests {inference_spec.max_new_tokens} new tokens, "
                    f"for a total of {requested_total}; maximum sequence "
                    f"length is {model_bundle.maximum_sequence_length}"
                )

            context_signal_tensor = (
                torch.tensor(
                    [context_signals],
                    dtype=torch.float32,
                    device=device,
                )
                if signal_dimension > 0
                else None
            )
            signal_scope = (
                injection.use_context_signals(
                    context_signal_tensor
                )
                if injection is not None
                else nullcontext()
            )
            with signal_scope, torch.no_grad():
                generated_ids = model_bundle.model.generate(
                    **tokenized_prompt,
                    **generation_arguments,
                )

            generated_token_ids = generated_ids[
                0,
                prompt_token_count:,
            ].tolist()
            generated_text = model_bundle.tokenizer.decode(
                generated_token_ids,
                skip_special_tokens=True,
            )
            results.append(
                build_generation_result(
                    model_bundle,
                    request.prompt,
                    generated_text,
                    generated_token_ids,
                )
            )
            if progress_callback is not None:
                progress_callback(
                    model_bundle.variant,
                    request_index + 1,
                    len(requests),
                )

        return results

    def compare(
        self,
        base_bundle: ModelBundle,
        irm_bundle: ModelBundle,
        requests: Sequence[GenerationRequest],
        inference_spec: InferenceSpec,
        device: torch.device,
        progress_callback: (
            Callable[[ModelVariant, int, int], None] | None
        ) = None,
    ) -> list[ComparisonResult]:
        if base_bundle.variant != ModelVariant.BASE:
            raise ValueError(
                "Base comparison bundle must use the base variant"
            )
        if irm_bundle.variant != ModelVariant.IRM:
            raise ValueError(
                "IRM comparison bundle must use the IRM variant"
            )
        if base_bundle.profile.name != irm_bundle.profile.name:
            raise ValueError(
                "Base and IRM comparison requires the same profile"
            )

        base_requests = tuple(
            GenerationRequest(prompt=request.prompt)
            for request in requests
        )
        base_results = self.generate(
            base_bundle,
            base_requests,
            inference_spec,
            device,
            progress_callback,
        )
        irm_results = self.generate(
            irm_bundle,
            requests,
            inference_spec,
            device,
            progress_callback,
        )

        return [
            ComparisonResult(
                prompt=request.prompt,
                base_result=base_result,
                irm_result=irm_result,
            )
            for request, base_result, irm_result in zip(
                requests,
                base_results,
                irm_results,
            )
        ]
