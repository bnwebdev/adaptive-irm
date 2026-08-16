from dataclasses import dataclass


@dataclass(frozen=True)
class SignalCondition:
    identifier: str
    family: str
    active_signals: tuple[str, ...]
    signal_values: tuple[float, ...]
