from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    profile: str
    weights_path: Path | None = None
