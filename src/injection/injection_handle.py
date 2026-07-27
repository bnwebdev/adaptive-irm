from collections.abc import Callable
from collections.abc import Iterator
from typing import Any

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

    def detach(self) -> None:
        if self.detach_callback is not None:
            self.detach_callback()
