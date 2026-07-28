from typing import Any

import torch

from injection import FeedForwardIRM


class LlamaInjectionController:
    def __init__(
        self,
        injection_module: FeedForwardIRM,
    ) -> None:
        self.injection_module = injection_module
        self.source_residual: torch.Tensor | None = None
        self.hook_handles: list[Any] = []

    def reset_forward_state(
        self,
        module: Any,
        arguments: tuple[Any, ...],
    ) -> None:
        self.source_residual = None
        self.injection_module.clear_cached_deltas()

    def remember_source_residual(
        self,
        module: Any,
        arguments: tuple[Any, ...],
    ) -> None:
        self.source_residual = arguments[0]

    def compute_from_attention(
        self,
        module: Any,
        arguments: tuple[Any, ...],
        output: Any,
    ) -> None:
        if self.source_residual is None:
            raise RuntimeError(
                "Llama source residual was not captured"
            )

        attention_output = (
            output[0] if isinstance(output, tuple) else output
        )
        post_attention_hidden_states = (
            self.source_residual + attention_output
        )
        self.injection_module.compute(
            post_attention_hidden_states
        )

    def create_injection_hook(
        self,
        layer_index: int,
    ):
        def inject_before_mlp(
            module: Any,
            arguments: tuple[Any, ...],
        ) -> tuple[Any, ...]:
            hidden_states = arguments[0]
            injected_hidden_states = (
                self.injection_module.apply_delta(
                    layer_index,
                    hidden_states,
                )
            )
            return (
                injected_hidden_states,
                *arguments[1:],
            )

        return inject_before_mlp

    def remove_hooks(self) -> None:
        for hook_handle in self.hook_handles:
            hook_handle.remove()
        self.hook_handles.clear()
