from dataclasses import dataclass
from pathlib import Path

from configuration.signal_stratification_spec import SignalStratificationSpec


@dataclass(frozen=True)
class DataSpec:
    directory: Path
    name: str
    batch_size: int = 8
    num_workers: int = 1
    signal_columns: tuple[str, ...] = ()
    signal_stratification: SignalStratificationSpec = SignalStratificationSpec()
