from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OutputSpec:
    root_directory: Path
    experiment_name: str
    enable_irm_logging: bool = False
    console: bool = True
    file_path: Path | None = None
