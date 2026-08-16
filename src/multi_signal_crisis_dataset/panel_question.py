from dataclasses import dataclass


@dataclass(frozen=True)
class PanelQuestion:
    identifier: str
    text: str
    source_crisis: str
