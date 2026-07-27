from pathlib import Path

from pytorch_lightning import seed_everything

from checkpoints import CheckpointIO
from configuration import load_experiment_config
from lightning.dataset import DataModule
from model_factory import create_model_factory
from model_factory import ModelVariant
from training.causal_lm_training_task import CausalLMTrainingTask
from training.create_trainer import create_trainer
from training.select_input_checkpoint import select_input_checkpoint
from training.temporarily_prepare_legacy_data_when_missing import (
    temporarily_prepare_legacy_data_when_missing,
)
from training.validate_training_sections import (
    validate_training_sections,
)


def train(configuration_path: Path) -> None:
    configuration = load_experiment_config(configuration_path)
    validate_training_sections(configuration)

    seed_everything(
        configuration.runtime.seed,
        workers=True,
    )

    model_factory = create_model_factory()
    model_bundle = model_factory.create_bundle(
        model_spec=configuration.model,
        variant=ModelVariant.IRM,
        irm_spec=configuration.irm,
    )

    input_checkpoint_path = select_input_checkpoint(
        model_spec=configuration.model,
        irm_spec=configuration.irm,
    )
    if input_checkpoint_path is not None:
        CheckpointIO().load(
            model_bundle,
            input_checkpoint_path,
            allow_base_checkpoint_for_irm=(
                configuration.irm.checkpoint_path is None
            ),
        )

    temporarily_prepare_legacy_data_when_missing(
        data_spec=configuration.data,
        tokenizer=model_bundle.tokenizer,
    )

    data_module = DataModule(
        data_spec=configuration.data,
        tokenizer=model_bundle.tokenizer,
        maximum_sequence_length=(
            model_bundle.profile.maximum_sequence_length
        ),
    )
    training_task = CausalLMTrainingTask(
        model_bundle=model_bundle,
        training_spec=configuration.training,
    )
    trainer = create_trainer(configuration)
    trainer.fit(
        training_task,
        datamodule=data_module,
    )
