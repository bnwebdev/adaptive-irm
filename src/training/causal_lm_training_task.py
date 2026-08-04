from typing import Any

import torch
from pytorch_lightning import LightningModule

from configuration import TrainingSpec
from model_factory import ModelBundle
from training.irm_freeze_policy import IRMFreezePolicy
from training.training_constants import TRAIN_LOSS_METRIC
from training.training_constants import VALIDATION_LOSS_METRIC
from training.training_constants import VALIDATION_PERPLEXITY_METRIC
from training.unpack_training_batch import unpack_training_batch


class CausalLMTrainingTask(LightningModule):
    def __init__(
        self,
        model_bundle: ModelBundle,
        training_spec: TrainingSpec,
    ):
        super().__init__()

        self.language_model = model_bundle.model
        self.tokenizer = model_bundle.tokenizer
        self.injection = model_bundle.injection
        self.training_spec = training_spec
        self.trainable_injection_parameters = (
            IRMFreezePolicy().apply(model_bundle)
        )

    def forward(self, **model_inputs):
        return self.language_model(**model_inputs)

    def training_step(
        self,
        batch,
        batch_index: int,
    ) -> torch.Tensor:
        (
            input_ids,
            attention_mask,
            labels,
            context_signals,
        ) = unpack_training_batch(batch)
        with self.injection.use_context_signals(context_signals):
            output = self.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

        self.log(
            TRAIN_LOSS_METRIC,
            output.loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return output.loss

    def validation_step(
        self,
        batch,
        batch_index: int,
    ) -> dict[str, Any]:
        (
            input_ids,
            attention_mask,
            labels,
            context_signals,
        ) = unpack_training_batch(batch)
        with self.injection.use_context_signals(context_signals):
            output = self.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        validation_perplexity = torch.exp(output.loss)

        self.log(
            VALIDATION_LOSS_METRIC,
            output.loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            VALIDATION_PERPLEXITY_METRIC,
            validation_perplexity,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return {
            "loss": output.loss,
            "prediction_token_ids": torch.argmax(
                output.logits,
                dim=-1,
            ).detach(),
        }

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.trainable_injection_parameters,
            lr=self.training_spec.learning_rate,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=1,
            gamma=self.training_spec.learning_rate_gamma,
        )
        return [optimizer], [scheduler]

    def state_dict(
        self,
        *arguments,
        **keyword_arguments,
    ):
        return self.language_model.state_dict(
            *arguments,
            **keyword_arguments,
        )

    def load_state_dict(
        self,
        state_dictionary,
        strict=True,
    ):
        return self.language_model.load_state_dict(
            state_dictionary,
            strict=strict,
        )
