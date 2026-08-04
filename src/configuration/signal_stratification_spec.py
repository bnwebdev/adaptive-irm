from dataclasses import dataclass


@dataclass(frozen=True)
class SignalStratificationSpec:
    enabled: bool = False
