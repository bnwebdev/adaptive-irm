from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataSpec:
    directory: Path
    name: str
    batch_size: int = 8
    num_workers: int = 1
