from pathlib import Path

from configuration.configuration_keys import (
    DATA,
    INFERENCE,
    IRM,
    MODEL,
    OUTPUT,
    RUNTIME,
    TRAINING,
)
from configuration.experiment_config import ExperimentConfig
from configuration.load_yaml_mapping import load_yaml_mapping
from configuration.parse_model_spec import parse_model_spec
from configuration.parse_optional_data_spec import parse_optional_data_spec
from configuration.parse_optional_inference_spec import parse_optional_inference_spec
from configuration.parse_optional_irm_spec import parse_optional_irm_spec
from configuration.parse_optional_training_spec import parse_optional_training_spec
from configuration.parse_output_spec import parse_output_spec
from configuration.parse_runtime_spec import parse_runtime_spec
from configuration.validate_configuration_root import validate_configuration_root
from configuration.validate_experiment_configuration import (
    validate_experiment_configuration,
)


def load_experiment_config(configuration_path: Path) -> ExperimentConfig:
    raw_configuration = load_yaml_mapping(configuration_path)
    validate_configuration_root(raw_configuration)

    configuration = ExperimentConfig(
        model=parse_model_spec(raw_configuration[MODEL]),
        irm=parse_optional_irm_spec(raw_configuration.get(IRM)),
        data=parse_optional_data_spec(raw_configuration.get(DATA)),
        training=parse_optional_training_spec(raw_configuration.get(TRAINING)),
        inference=parse_optional_inference_spec(raw_configuration.get(INFERENCE)),
        runtime=parse_runtime_spec(raw_configuration.get(RUNTIME, {})),
        output=parse_output_spec(raw_configuration[OUTPUT]),
    )
    validate_experiment_configuration(configuration)
    return configuration
