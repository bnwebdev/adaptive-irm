from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeSpec:
    accelerator: str = "auto"
    devices: int = 1
    number_of_nodes: int = 1
    use_slurm: bool = False
    seed: int = 42
