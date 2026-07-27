from pathlib import Path

from configuration import ConfigurationError
from configuration import load_experiment_config
from data_preparation.dataset_preparer import DatasetPreparer
from model_factory import create_model_factory


def prepare_data(
    configuration_path: Path,
    force: bool = False,
) -> None:
    configuration = load_experiment_config(configuration_path)
    if configuration.data is None:
        raise ConfigurationError(
            "Data preparation requires a data section"
        )

    model_factory = create_model_factory()
    tokenizer = model_factory.create_tokenizer(
        configuration.model
    )
    DatasetPreparer().prepare(
        data_spec=configuration.data,
        tokenizer=tokenizer,
        force=force,
    )
