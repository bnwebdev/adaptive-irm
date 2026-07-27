from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint

from configuration import OutputSpec
from configuration import TrainingSpec
from training.print_callback import PrintCallback
from training.training_constants import CHECKPOINT_DIRECTORY_NAME
from training.training_constants import CHECKPOINT_FILENAME
from training.training_constants import VALIDATION_LOSS_METRIC
from training.validation_prediction_writer import (
    ValidationPredictionWriter,
)


def build_training_callbacks(
    training_spec: TrainingSpec,
    output_spec: OutputSpec,
) -> list:
    return [
        EarlyStopping(
            VALIDATION_LOSS_METRIC,
            patience=training_spec.early_stopping_patience,
            mode="min",
            verbose=True,
        ),
        PrintCallback(),
        ModelCheckpoint(
            dirpath=(
                output_spec.root_directory
                / CHECKPOINT_DIRECTORY_NAME
            ),
            filename=CHECKPOINT_FILENAME,
            save_top_k=training_spec.save_top_k,
            monitor=VALIDATION_LOSS_METRIC,
            mode="min",
            every_n_epochs=1,
        ),
        ValidationPredictionWriter(output_spec),
    ]
