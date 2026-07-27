from collections.abc import Mapping
from typing import Any

from configuration.configuration_error import ConfigurationError
from configuration.configuration_keys import (
    ACCELERATOR,
    DEVICES,
    NUMBER_OF_NODES,
    RUNTIME,
    SEED,
    USE_SLURM,
)
from configuration.runtime_spec import RuntimeSpec


def parse_runtime_spec(raw_runtime: Any) -> RuntimeSpec:
    if not isinstance(raw_runtime, Mapping):
        raise ConfigurationError(f"{RUNTIME} must be a mapping")

    accelerator = raw_runtime.get(ACCELERATOR, "auto")
    if not isinstance(accelerator, str) or not accelerator.strip():
        raise ConfigurationError(
            f"{RUNTIME}.{ACCELERATOR} must be a non-empty string"
        )

    devices = raw_runtime.get(DEVICES, 1)
    if not isinstance(devices, int) or isinstance(devices, bool) or devices <= 0:
        raise ConfigurationError(f"{RUNTIME}.{DEVICES} must be a positive integer")

    number_of_nodes = raw_runtime.get(NUMBER_OF_NODES, 1)
    if (
        not isinstance(number_of_nodes, int)
        or isinstance(number_of_nodes, bool)
        or number_of_nodes <= 0
    ):
        raise ConfigurationError(
            f"{RUNTIME}.{NUMBER_OF_NODES} must be a positive integer"
        )

    use_slurm = raw_runtime.get(USE_SLURM, False)
    if not isinstance(use_slurm, bool):
        raise ConfigurationError(f"{RUNTIME}.{USE_SLURM} must be a boolean")

    seed = raw_runtime.get(SEED, 42)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigurationError(f"{RUNTIME}.{SEED} must be an integer")

    return RuntimeSpec(
        accelerator=accelerator.strip(),
        devices=devices,
        number_of_nodes=number_of_nodes,
        use_slurm=use_slurm,
        seed=seed,
    )
