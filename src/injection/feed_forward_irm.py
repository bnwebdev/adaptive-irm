from typing import Any

import torch
from torch import nn

from injection.injection_module import InjectionModule


class FeedForwardIRM(InjectionModule):
    def __init__(
        self,
        hidden_size: int,
        target_layers: list[int],
        size_modifier: int = 3,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.target_layers = list(target_layers)
        self.enabled = True
        self.latest_deltas: torch.Tensor | None = None

        expanded_size = hidden_size * size_modifier

        self.network = nn.Sequential(
            nn.Linear(hidden_size, expanded_size),
            nn.ReLU(),
            nn.Linear(expanded_size, expanded_size),
            nn.ReLU(),
            nn.Linear(expanded_size, expanded_size),
            nn.ReLU(),
            nn.Linear(expanded_size, expanded_size),
            nn.ReLU(),
            nn.Linear(
                expanded_size,
                hidden_size * len(target_layers),
            ),
        )

    def compute(
        self,
        source_hidden_states: torch.Tensor,
    ) -> None:
        batch_size = source_hidden_states.shape[0]
        network_output = self.network(source_hidden_states)

        self.latest_deltas = network_output.view(
            batch_size,
            -1,
            self.hidden_size,
            len(self.target_layers),
        )

    def apply_delta(
        self,
        layer_index: int,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if not self.enabled:
            return hidden_states

        if self.latest_deltas is None:
            raise RuntimeError(
                "IRM.compute() must run before a delta is applied"
            )

        if layer_index not in self.target_layers:
            raise ValueError(
                f"Layer {layer_index} is not an IRM target layer"
            )

        delta_position = self.target_layers.index(layer_index)
        layer_delta = self.latest_deltas[
            :, :, :, delta_position
        ]

        if layer_delta.shape != hidden_states.shape:
            raise RuntimeError(
                "IRM delta shape does not match hidden-state shape"
            )

        return hidden_states + layer_delta

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def diagnostics(self) -> dict[str, Any]:
        return {"latest_deltas": self.latest_deltas}

    def clear_cached_deltas(self) -> None:
        self.latest_deltas = None

    def _load_from_state_dict(
        self,
        state_dictionary,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_messages,
    ):
        legacy_prefix = f"{prefix}basic_forward."
        current_prefix = f"{prefix}network."

        for key in list(state_dictionary):
            if key.startswith(legacy_prefix):
                suffix = key[len(legacy_prefix):]
                current_key = f"{current_prefix}{suffix}"
                if current_key not in state_dictionary:
                    state_dictionary[current_key] = (
                        state_dictionary[key]
                    )
                del state_dictionary[key]

        super()._load_from_state_dict(
            state_dictionary,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_messages,
        )
