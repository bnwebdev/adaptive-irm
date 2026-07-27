from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.loggers import TensorBoardLogger

from configuration import OutputSpec
from training.training_constants import CSV_LOGGER_NAME
from training.training_constants import TENSORBOARD_LOGGER_NAME


def build_training_loggers(
    output_spec: OutputSpec,
) -> list:
    return [
        CSVLogger(
            save_dir=output_spec.root_directory,
            name=CSV_LOGGER_NAME,
        ),
        TensorBoardLogger(
            save_dir=output_spec.root_directory,
            name=TENSORBOARD_LOGGER_NAME,
        ),
    ]
