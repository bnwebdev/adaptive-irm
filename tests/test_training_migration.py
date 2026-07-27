import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from unittest.mock import patch

from configuration import DataSpec
from configuration import ExperimentConfig
from configuration import IRMSpec
from configuration import ModelSpec
from configuration import OutputSpec
from configuration import RuntimeSpec
from configuration import TrainingSpec
from lightning.dataset import DataModule
from training.create_trainer import create_trainer
from training.select_input_checkpoint import select_input_checkpoint
from training.train import train
from training.temporarily_prepare_legacy_data_when_missing import (
    temporarily_prepare_legacy_data_when_missing,
)
from training.validate_training_sections import (
    validate_training_sections,
)


class TrainingMigrationTest(unittest.TestCase):
    def create_configuration(
        self,
        *,
        irm_spec=None,
        data_spec=None,
        training_spec=None,
    ) -> ExperimentConfig:
        return ExperimentConfig(
            model=ModelSpec(
                provider="llama",
                profile="llama2_7b_chat",
                weights_path=Path("base.ckpt"),
            ),
            irm=(
                irm_spec
                if irm_spec is not None
                else IRMSpec(
                    source_layer=0,
                    target_layers=(1,),
                )
            ),
            data=(
                data_spec
                if data_spec is not None
                else DataSpec(
                    directory=Path("datasets/example"),
                    name="example",
                )
            ),
            training=(
                training_spec
                if training_spec is not None
                else TrainingSpec()
            ),
            inference=None,
            runtime=RuntimeSpec(
                accelerator="cpu",
                devices=1,
            ),
            output=OutputSpec(
                root_directory=Path("runs/example"),
                experiment_name="example",
            ),
        )

    def test_missing_training_sections_name_the_section(self):
        configuration = self.create_configuration()

        for section_name in ("irm", "data", "training"):
            incomplete_configuration = replace(
                configuration,
                **{section_name: None},
            )

            with self.assertRaisesRegex(
                ValueError,
                f"^{section_name} configuration is required for training$",
            ):
                validate_training_sections(
                    incomplete_configuration
                )

    def test_input_checkpoint_prefers_irm_checkpoint(self):
        model_spec = ModelSpec(
            provider="llama",
            profile="llama2_7b_chat",
            weights_path=Path("base.ckpt"),
        )

        self.assertEqual(
            select_input_checkpoint(
                model_spec,
                IRMSpec(
                    source_layer=0,
                    target_layers=(1,),
                    checkpoint_path=Path("irm.ckpt"),
                ),
            ),
            Path("irm.ckpt"),
        )
        self.assertEqual(
            select_input_checkpoint(
                model_spec,
                IRMSpec(
                    source_layer=0,
                    target_layers=(1,),
                ),
            ),
            Path("base.ckpt"),
        )

    def test_data_module_uses_explicit_typed_dependencies(self):
        tokenizer = Mock(
            pad_token_id=2,
            bos_token_id=1,
            eos_token_id=2,
        )
        data_spec = DataSpec(
            directory=Path("datasets/example"),
            name="example",
            batch_size=4,
            num_workers=0,
        )

        data_module = DataModule(
            data_spec,
            tokenizer,
            maximum_sequence_length=128,
        )

        self.assertEqual(
            data_module.train_path,
            Path("datasets/example/tokenized/example_train.pkl"),
        )
        self.assertEqual(
            data_module.validation_path,
            Path("datasets/example/tokenized/example_val.pkl"),
        )
        self.assertEqual(
            data_module.test_path,
            Path("datasets/example/tokenized/example_test.pkl"),
        )
        self.assertEqual(data_module.batch_size, 4)
        self.assertEqual(data_module.maximum_sequence_length, 128)

    @patch(
        "training.temporarily_prepare_legacy_data_when_missing."
        "split_legacy_dataset"
    )
    def test_legacy_preparation_skips_existing_outputs(
        self,
        split_data,
    ):
        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="example",
            )
            tokenized_directory = (
                data_spec.directory / "tokenized"
            )
            tokenized_directory.mkdir()
            for split_name in ("train", "val", "test"):
                (
                    tokenized_directory
                    / f"example_{split_name}.pkl"
                ).touch()

            temporarily_prepare_legacy_data_when_missing(
                data_spec,
                Mock(),
            )

        split_data.assert_not_called()

    @patch(
        "training.temporarily_prepare_legacy_data_when_missing."
        "tokenize_legacy_split_dataframe"
    )
    @patch(
        "training.temporarily_prepare_legacy_data_when_missing."
        "split_legacy_dataset"
    )
    def test_legacy_preparation_preserves_swapped_split_mapping(
        self,
        split_data,
        tokenize_dataframe,
    ):
        tokenized_dataframes = [
            Mock(),
            Mock(),
            Mock(),
        ]
        tokenize_dataframe.side_effect = tokenized_dataframes

        with TemporaryDirectory() as temporary_directory:
            data_spec = DataSpec(
                directory=Path(temporary_directory),
                name="example",
            )
            temporarily_prepare_legacy_data_when_missing(
                data_spec,
                Mock(),
            )

            source_paths = [
                call.args[0]
                for call in tokenize_dataframe.call_args_list
            ]
            self.assertEqual(
                source_paths,
                [
                    data_spec.directory
                    / "split"
                    / "example_train.csv",
                    data_spec.directory
                    / "split"
                    / "example_test.csv",
                    data_spec.directory
                    / "split"
                    / "example_val.csv",
                ],
            )
            output_paths = [
                dataframe.to_pickle.call_args.args[0]
                for dataframe in tokenized_dataframes
            ]
            self.assertEqual(
                output_paths,
                [
                    data_spec.directory
                    / "tokenized"
                    / "example_train.pkl",
                    data_spec.directory
                    / "tokenized"
                    / "example_val.pkl",
                    data_spec.directory
                    / "tokenized"
                    / "example_test.pkl",
                ],
            )

        split_data.assert_called_once_with(data_spec)

    @patch("training.create_trainer.build_training_loggers")
    @patch("training.create_trainer.build_training_callbacks")
    @patch("training.create_trainer.Trainer")
    def test_local_trainer_uses_typed_runtime_and_training_values(
        self,
        trainer_class,
        build_callbacks,
        build_loggers,
    ):
        configuration = self.create_configuration(
            training_spec=TrainingSpec(
                epochs=2,
                gradient_accumulation_steps=3,
                validation_check_interval=0.5,
                log_every_n_steps=7,
            )
        )
        callbacks = [Mock()]
        loggers = [Mock()]
        build_callbacks.return_value = callbacks
        build_loggers.return_value = loggers

        create_trainer(configuration)

        trainer_class.assert_called_once_with(
            accelerator="cpu",
            devices=1,
            accumulate_grad_batches=3,
            max_epochs=2,
            val_check_interval=0.5,
            log_every_n_steps=7,
            callbacks=callbacks,
            logger=loggers,
            default_root_dir=Path("runs/example"),
        )

    @patch("training.train.create_trainer")
    @patch("training.train.CausalLMTrainingTask")
    @patch("training.train.DataModule")
    @patch(
        "training.train."
        "temporarily_prepare_legacy_data_when_missing"
    )
    @patch("training.train.CheckpointIO")
    @patch("training.train.create_model_factory")
    @patch("training.train.seed_everything")
    @patch("training.train.load_experiment_config")
    def test_training_orchestrates_factory_bundle_and_generic_task(
        self,
        load_configuration,
        seed_everything,
        create_factory,
        checkpoint_io_class,
        prepare_data,
        data_module_class,
        training_task_class,
        create_trainer_mock,
    ):
        configuration = self.create_configuration()
        load_configuration.return_value = configuration
        model_bundle = Mock()
        model_bundle.tokenizer = Mock()
        model_bundle.profile.maximum_sequence_length = 128
        factory = create_factory.return_value
        factory.create_bundle.return_value = model_bundle
        trainer = create_trainer_mock.return_value

        train(Path("training.yaml"))

        seed_everything.assert_called_once_with(
            42,
            workers=True,
        )
        checkpoint_io_class.return_value.load.assert_called_once_with(
            model_bundle,
            Path("base.ckpt"),
            allow_base_checkpoint_for_irm=True,
        )
        prepare_data.assert_called_once_with(
            data_spec=configuration.data,
            tokenizer=model_bundle.tokenizer,
        )
        training_task_class.assert_called_once_with(
            model_bundle=model_bundle,
            training_spec=configuration.training,
        )
        trainer.fit.assert_called_once_with(
            training_task_class.return_value,
            datamodule=data_module_class.return_value,
        )

    def test_entrypoint_contains_only_argument_orchestration(self):
        entrypoint_source = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "injected_train.py"
        ).read_text(encoding="utf-8")

        for forbidden_import in (
            "llama_models",
            "SLURMEnvironment",
            "LlamaTokenizer",
            "Struct",
            "tokenize_data",
        ):
            self.assertNotIn(
                forbidden_import,
                entrypoint_source,
            )


if __name__ == "__main__":
    unittest.main()
