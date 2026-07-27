from typing import Any

from pytorch_lightning import Callback
from pytorch_lightning import LightningModule
from pytorch_lightning import Trainer

from configuration import OutputSpec
from training.training_constants import (
    VALIDATION_PREDICTIONS_FILE_NAME,
)


class ValidationPredictionWriter(Callback):
    def __init__(self, output_spec: OutputSpec):
        self.output_spec = output_spec
        self.predictions: list[str] = []

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        lightning_module: LightningModule,
        outputs: dict[str, Any] | None,
        batch,
        batch_index: int,
        dataloader_index: int = 0,
    ) -> None:
        if (
            not lightning_module.training_spec.save_predictions
            or outputs is None
        ):
            return

        prediction_token_ids = outputs["prediction_token_ids"]
        decoded_predictions = lightning_module.tokenizer.batch_decode(
            prediction_token_ids.detach().cpu().tolist()
        )
        self.predictions.extend(decoded_predictions)

    def on_validation_epoch_end(
        self,
        trainer: Trainer,
        lightning_module: LightningModule,
    ) -> None:
        if not self.predictions:
            return

        self.output_spec.root_directory.mkdir(
            parents=True,
            exist_ok=True,
        )
        output_path = (
            self.output_spec.root_directory
            / VALIDATION_PREDICTIONS_FILE_NAME
        )
        with output_path.open("a", encoding="utf-8") as output_file:
            for prediction in self.predictions:
                output_file.write(
                    f"{trainer.current_epoch}: {prediction}\n"
                )

        self.predictions.clear()
