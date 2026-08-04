from abc import ABC
from abc import abstractmethod
from typing import Any

import torch
from torch import nn


class InjectionModule(nn.Module, ABC):
    @abstractmethod
    def context_signal_dimension(self) -> int:
        ...

    @abstractmethod
    def bind_context_signals(
        self,
        context_signals: torch.Tensor | None,
    ) -> torch.Tensor | None:
        ...

    @abstractmethod
    def restore_context_signals(
        self,
        context_signals: torch.Tensor | None,
    ) -> None:
        ...

    @abstractmethod
    def compute(
        self,
        source_hidden_states: torch.Tensor,
    ) -> None:
        ...

    @abstractmethod
    def apply_delta(
        self,
        layer_index: int,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        ...

    @abstractmethod
    def set_enabled(self, enabled: bool) -> None:
        ...

    @abstractmethod
    def diagnostics(self) -> dict[str, Any]:
        ...
