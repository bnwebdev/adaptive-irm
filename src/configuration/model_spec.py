from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    profile: str
    weights_path: Path | None = None
    maximum_sequence_length: int | None = None
