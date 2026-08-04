from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IRMSpec:
    source_layer: int
    target_layers: tuple[int, ...]
    size_modifier: int = 3
    regularize_loss: bool = False
    checkpoint_path: Path | None = None
    signal_dimension: int = 0
