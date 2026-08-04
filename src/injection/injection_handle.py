from collections.abc import Callable
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from injection.injection_module import InjectionModule


class InjectionHandle:
    def __init__(
        self,
        module: InjectionModule,
        detach_callback: Callable[[], None] | None = None,
    ):
        self.module = module
        self.detach_callback = detach_callback

    def parameters(self) -> Iterator[nn.Parameter]:
        return self.module.parameters()

    def enable(self) -> None:
        self.module.set_enabled(True)

    def disable(self) -> None:
        self.module.set_enabled(False)

    def diagnostics(self) -> dict[str, Any]:
        return self.module.diagnostics()

    @property
    def signal_dimension(self) -> int:
        return self.module.context_signal_dimension()

    @contextmanager
    def use_context_signals(
        self,
        context_signals: torch.Tensor | None,
    ) -> Iterator[None]:
        previous_context_signals = (
            self.module.bind_context_signals(context_signals)
        )
        try:
            yield
        finally:
            self.module.restore_context_signals(
                previous_context_signals
            )

    def detach(self) -> None:
        if self.detach_callback is not None:
            self.detach_callback()
