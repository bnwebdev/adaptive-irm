from dataclasses import dataclass

from configuration.configuration_error import ConfigurationError
from configuration.validate_context_signals import validate_context_signals


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    context_signals: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ConfigurationError(
                "generation request prompt must be a non-empty string"
            )
        if not isinstance(self.context_signals, tuple):
            raise ConfigurationError(
                "generation request context_signals must be a tuple"
            )
        normalized_signals = validate_context_signals(
            self.context_signals,
            expected_dimension=len(self.context_signals),
            location="generation request context_signals",
        )
        object.__setattr__(self, "context_signals", normalized_signals)
