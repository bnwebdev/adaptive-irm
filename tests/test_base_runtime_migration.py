import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import torch

import injected_inference
import setup
from configuration import ExperimentConfig
from configuration import ModelSpec
from configuration import OutputSpec
from configuration import RuntimeSpec
from model_factory import ModelVariant
from utils.parse_setup_arguments import parse_setup_arguments
from utils.require_base_checkpoint_path import require_base_checkpoint_path
from utils.validate_base_checkpoint_keys import (
    validate_base_checkpoint_keys,
)


class BaseRuntimeMigrationTest(unittest.TestCase):
    def test_setup_argument_parser_returns_configuration_path(self):
        arguments = parse_setup_arguments(["configs/example.yaml"])

        self.assertEqual(
            arguments.configuration_path,
            Path("configs/example.yaml"),
        )

    def test_checkpoint_path_is_required(self):
        model_spec = ModelSpec(
            provider="llama",
            profile="llama2_7b_chat",
        )

        with self.assertRaisesRegex(
            ValueError,
            r"model\.weights_path is required",
        ):
            require_base_checkpoint_path(model_spec)

    def test_checkpoint_key_validation_accepts_exact_match(self):
        validate_base_checkpoint_keys([], [])

    def test_checkpoint_key_validation_reports_both_key_groups(self):
        with self.assertRaisesRegex(
            ValueError,
            "missing keys: model.weight; unexpected keys: old.weight",
        ):
            validate_base_checkpoint_keys(
                ["model.weight"],
                ["old.weight"],
            )

    @patch("setup.torch.save")
    @patch("setup.create_model_factory")
    @patch("setup.load_experiment_config")
    @patch("setup.parse_setup_arguments")
    def test_setup_saves_factory_model_state_dictionary(
        self,
        parse_arguments,
        load_configuration,
        create_factory,
        save,
    ):
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory)
                / "checkpoints"
                / "base.ckpt"
            )
            model_spec = ModelSpec(
                provider="llama",
                profile="llama2_7b_chat",
                weights_path=checkpoint_path,
            )
            configuration = self.create_configuration(model_spec)
            model = Mock()
            model.state_dict.return_value = {"model.weight": "weight"}
            bundle = Mock()
            bundle.model = model
            bundle.profile.model_id = "model-id"
            factory = Mock()
            factory.create_bundle.return_value = bundle

            parse_arguments.return_value = argparse.Namespace(
                configuration_path=Path("experiment.yaml")
            )
            load_configuration.return_value = configuration
            create_factory.return_value = factory

            setup.main()

            factory.create_bundle.assert_called_once_with(
                model_spec=model_spec,
                variant=ModelVariant.BASE,
            )
            save.assert_called_once_with(
                {"state_dict": {"model.weight": "weight"}},
                checkpoint_path,
            )
            self.assertTrue(checkpoint_path.parent.is_dir())

    @patch("injected_inference.torch.load")
    @patch("injected_inference.create_model_factory")
    def test_static_base_inference_uses_bundle_model_and_tokenizer(
        self,
        create_factory,
        load_checkpoint,
    ):
        model_spec = ModelSpec(
            provider="llama",
            profile="llama2_7b_chat",
            weights_path=Path("base.ckpt"),
        )
        configuration = self.create_configuration(model_spec)
        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        tokenizer.pad_token_id = 2
        tokenizer._decode.return_value = "decoded"
        model = Mock()
        model.load_state_dict.return_value = ([], [])
        model.generate.return_value = torch.tensor([[1, 2, 3]])
        bundle = Mock(model=model, tokenizer=tokenizer)
        factory = Mock()
        factory.create_bundle.return_value = bundle
        create_factory.return_value = factory
        load_checkpoint.return_value = {
            "state_dict": {"model.weight": "weight"}
        }

        injected_inference.generate_from_model(
            "static_load",
            Mock(name="legacy_tokenizer"),
            configuration,
            prompt_list=("prompt",),
        )

        factory.create_bundle.assert_called_once_with(
            model_spec=model_spec,
            variant=ModelVariant.BASE,
        )
        tokenizer.encode.assert_called_once_with("prompt")
        model.load_state_dict.assert_called_once_with(
            {"model.weight": "weight"},
            strict=False,
        )
        load_checkpoint.assert_called_once_with(
            Path("base.ckpt"),
            map_location="cpu",
        )
        model.log_irm.assert_not_called()

    @staticmethod
    def create_configuration(model_spec):
        return ExperimentConfig(
            model=model_spec,
            irm=None,
            data=None,
            training=None,
            inference=None,
            runtime=RuntimeSpec(),
            output=OutputSpec(
                root_directory=Path("runs"),
                experiment_name="test",
            ),
        )


if __name__ == "__main__":
    unittest.main()
