from typing import Any

import torch
from torch import nn

from injection.calculate_delta_magnitude_diagnostic import (
    calculate_delta_magnitude_diagnostic,
)
from injection.diagnostic_constants import LATEST_LAYER_DIAGNOSTICS
from injection.injection_module import InjectionModule


class FeedForwardIRM(InjectionModule):
    def __init__(
        self,
        hidden_size: int,
        target_layers: list[int],
        size_modifier: int = 3,
        signal_dimension: int = 0,
    ):
        super().__init__()

        if signal_dimension < 0:
            raise ValueError(
                "IRM signal dimension must be non-negative"
            )

        self.hidden_size = hidden_size
        self.target_layers = list(target_layers)
        self.signal_dimension = signal_dimension
        self.enabled = True
        self.latest_deltas: torch.Tensor | None = None
        self.latest_layer_diagnostics: dict[
            int,
            dict[str, float] | None,
        ] = self._empty_layer_diagnostics()
        self._context_signals: torch.Tensor | None = None

        expanded_size = hidden_size * size_modifier
        network_input_size = hidden_size + signal_dimension

        self.network = nn.Sequential(
            nn.Linear(network_input_size, expanded_size),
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

    def context_signal_dimension(self) -> int:
        return self.signal_dimension

    def bind_context_signals(
        self,
        context_signals: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if context_signals is not None:
            self._validate_context_signal_values(context_signals)
        previous_context_signals = self._context_signals
        self._context_signals = context_signals
        return previous_context_signals

    def restore_context_signals(
        self,
        context_signals: torch.Tensor | None,
    ) -> None:
        self._context_signals = context_signals

    def compute(
        self,
        source_hidden_states: torch.Tensor,
    ) -> None:
        batch_size = source_hidden_states.shape[0]
        network_input = self._build_network_input(
            source_hidden_states
        )
        network_output = self.network(network_input)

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

        self.latest_layer_diagnostics[layer_index] = (
            calculate_delta_magnitude_diagnostic(
                layer_delta,
                hidden_states,
            )
        )
        return hidden_states + layer_delta

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def diagnostics(self) -> dict[str, Any]:
        return {
            "latest_deltas": self.latest_deltas,
            "context_signals": self._context_signals,
            LATEST_LAYER_DIAGNOSTICS: {
                layer_index: (
                    dict(layer_diagnostic)
                    if layer_diagnostic is not None
                    else None
                )
                for layer_index, layer_diagnostic in (
                    self.latest_layer_diagnostics.items()
                )
            },
        }

    def clear_cached_deltas(self) -> None:
        self.latest_deltas = None
        self.latest_layer_diagnostics = (
            self._empty_layer_diagnostics()
        )

    def _empty_layer_diagnostics(
        self,
    ) -> dict[int, dict[str, float] | None]:
        return {
            layer_index: None
            for layer_index in self.target_layers
        }

    def _build_network_input(
        self,
        source_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.signal_dimension == 0:
            return source_hidden_states

        if self._context_signals is None:
            raise RuntimeError(
                "Adaptive IRM requires context signals for the current operation"
            )

        batch_size, sequence_length = source_hidden_states.shape[:2]
        actual_batch_size = self._context_signals.shape[0]
        if actual_batch_size != batch_size:
            raise ValueError(
                "IRM context signal shape must be "
                f"({batch_size}, {self.signal_dimension}); received "
                f"{tuple(self._context_signals.shape)}"
            )

        context_signals = self._context_signals.to(
            device=source_hidden_states.device,
            dtype=source_hidden_states.dtype,
        )
        expanded_context_signals = context_signals.unsqueeze(1).expand(
            batch_size,
            sequence_length,
            self.signal_dimension,
        )
        return torch.cat(
            (source_hidden_states, expanded_context_signals),
            dim=-1,
        )

    def _validate_context_signal_values(
        self,
        context_signals: torch.Tensor,
    ) -> None:
        if not isinstance(context_signals, torch.Tensor):
            raise TypeError("IRM context signals must be a tensor")

        if context_signals.ndim != 2:
            raise ValueError(
                "IRM context signals must have rank 2; received shape "
                f"{tuple(context_signals.shape)}"
            )

        actual_signal_dimension = context_signals.shape[1]
        if actual_signal_dimension != self.signal_dimension:
            raise ValueError(
                "IRM context signal dimension must be "
                f"{self.signal_dimension}; received shape "
                f"{tuple(context_signals.shape)}"
            )

        if context_signals.dtype == torch.bool or context_signals.is_complex():
            raise TypeError(
                "IRM context signals must contain real numeric values"
            )

        if not torch.isfinite(context_signals).all().item():
            raise ValueError(
                "IRM context signals must contain only finite values"
            )

        if (
            (context_signals < 0.0).any().item()
            or (context_signals > 1.0).any().item()
        ):
            raise ValueError(
                "IRM context signal values must be within [0, 1]"
            )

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
