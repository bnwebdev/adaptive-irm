from dataclasses import dataclass

from configuration.data_spec import DataSpec
from configuration.inference_spec import InferenceSpec
from configuration.irm_spec import IRMSpec
from configuration.model_spec import ModelSpec
from configuration.output_spec import OutputSpec
from configuration.runtime_spec import RuntimeSpec
from configuration.training_spec import TrainingSpec


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelSpec
    irm: IRMSpec | None
    data: DataSpec | None
    training: TrainingSpec | None
    inference: InferenceSpec | None
    runtime: RuntimeSpec
    output: OutputSpec
