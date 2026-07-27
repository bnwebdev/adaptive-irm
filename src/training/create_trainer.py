from pytorch_lightning import Trainer

from configuration import ExperimentConfig
from training.build_training_callbacks import (
    build_training_callbacks,
)
from training.build_training_loggers import build_training_loggers
from training.validate_training_sections import (
    validate_training_sections,
)


def create_trainer(
    configuration: ExperimentConfig,
) -> Trainer:
    validate_training_sections(configuration)
    return Trainer(
        accelerator=configuration.runtime.accelerator,
        devices=configuration.runtime.devices,
        accumulate_grad_batches=(
            configuration.training.gradient_accumulation_steps
        ),
        max_epochs=configuration.training.epochs,
        val_check_interval=(
            configuration.training.validation_check_interval
        ),
        log_every_n_steps=(
            configuration.training.log_every_n_steps
        ),
        callbacks=build_training_callbacks(
            configuration.training,
            configuration.output,
        ),
        logger=build_training_loggers(configuration.output),
        default_root_dir=configuration.output.root_directory,
    )
