import argparse
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import injected_inference
from configuration import InferenceSpec
from configuration import IRMSpec
from configuration import ModelSpec
from inference import ComparisonResult
from inference import GenerationResult
from model_factory import ModelVariant
from utils.parse_inference_arguments import (
    parse_inference_arguments,
)


class InferenceEntrypointTest(unittest.TestCase):
    def test_argument_parser_supports_all_variants_and_prompts(self):
        for variant in ("base", "irm", "compare"):
            arguments = parse_inference_arguments(
                [
                    "experiment.yaml",
                    "--variant",
                    variant,
                    "--prompt",
                    "first",
                    "--prompt",
                    "second",
                ]
            )

            self.assertEqual(
                arguments.configuration_path,
                Path("experiment.yaml"),
            )
            self.assertEqual(arguments.variant, variant)
            self.assertEqual(
                arguments.prompts,
                ["first", "second"],
            )

    @patch("injected_inference.torch.cuda.is_available")
    @patch("injected_inference.InferenceRunner")
    @patch("injected_inference.CheckpointIO")
    @patch("injected_inference.create_model_factory")
    @patch("injected_inference.load_experiment_config")
    @patch("injected_inference.parse_inference_arguments")
    def test_base_mode_uses_cli_prompt_and_labels_output(
        self,
        parse_arguments,
        load_configuration,
        create_factory,
        checkpoint_io_class,
        inference_runner_class,
        cuda_available,
    ):
        configuration = self.create_configuration()
        parse_arguments.return_value = argparse.Namespace(
            configuration_path=Path("experiment.yaml"),
            variant="base",
            prompts=["CLI prompt"],
        )
        load_configuration.return_value = configuration
        base_bundle = Mock()
        factory = create_factory.return_value
        factory.create_bundle.return_value = base_bundle
        inference_runner_class.return_value.generate.return_value = [
            GenerationResult(
                variant=ModelVariant.BASE,
                prompt="CLI prompt",
                generated_text="base text",
                generated_token_ids=[1],
                injection_diagnostics=None,
            )
        ]
        cuda_available.return_value = False

        output = io.StringIO()
        with redirect_stdout(output):
            injected_inference.main()

        self.assertIn("[base] CLI prompt", output.getvalue())
        factory.create_bundle.assert_called_once_with(
            configuration.model,
            ModelVariant.BASE,
        )
        checkpoint_io_class.return_value.load.assert_called_once_with(
            base_bundle,
            configuration.model.weights_path,
        )

    @patch("injected_inference.torch.cuda.is_available")
    @patch("injected_inference.InferenceRunner")
    @patch("injected_inference.CheckpointIO")
    @patch("injected_inference.create_model_factory")
    @patch("injected_inference.load_experiment_config")
    @patch("injected_inference.parse_inference_arguments")
    def test_compare_mode_labels_both_variants(
        self,
        parse_arguments,
        load_configuration,
        create_factory,
        checkpoint_io_class,
        inference_runner_class,
        cuda_available,
    ):
        configuration = self.create_configuration()
        parse_arguments.return_value = argparse.Namespace(
            configuration_path=Path("experiment.yaml"),
            variant="compare",
            prompts=None,
        )
        load_configuration.return_value = configuration
        base_bundle = Mock()
        irm_bundle = Mock()
        create_factory.return_value.create_bundle.side_effect = [
            irm_bundle,
            base_bundle,
        ]
        base_result = GenerationResult(
            ModelVariant.BASE,
            "configured prompt",
            "base text",
            [1],
            None,
        )
        irm_result = GenerationResult(
            ModelVariant.IRM,
            "configured prompt",
            "irm text",
            [2],
            {},
        )
        inference_runner_class.return_value.compare.return_value = [
            ComparisonResult(
                "configured prompt",
                base_result,
                irm_result,
            )
        ]
        cuda_available.return_value = False

        output = io.StringIO()
        with redirect_stdout(output):
            injected_inference.main()

        self.assertIn("[base] configured prompt", output.getvalue())
        self.assertIn("[irm] configured prompt", output.getvalue())
        self.assertEqual(
            checkpoint_io_class.return_value.load.call_count,
            2,
        )

    @patch("injected_inference.torch.cuda.is_available")
    @patch("injected_inference.InferenceRunner")
    @patch("injected_inference.CheckpointIO")
    @patch("injected_inference.create_model_factory")
    @patch("injected_inference.load_experiment_config")
    @patch("injected_inference.parse_inference_arguments")
    def test_irm_mode_uses_gpt2_bundle_and_checkpoint(
        self,
        parse_arguments,
        load_configuration,
        create_factory,
        checkpoint_io_class,
        inference_runner_class,
        cuda_available,
    ):
        configuration = self.create_configuration()
        parse_arguments.return_value = argparse.Namespace(
            configuration_path=Path("configs/gpt2.example.yaml"),
            variant="irm",
            prompts=None,
        )
        load_configuration.return_value = configuration
        irm_bundle = Mock()
        create_factory.return_value.create_bundle.return_value = (
            irm_bundle
        )
        inference_runner_class.return_value.generate.return_value = [
            GenerationResult(
                ModelVariant.IRM,
                "configured prompt",
                "irm text",
                [2],
                {},
            )
        ]
        cuda_available.return_value = False

        output = io.StringIO()
        with redirect_stdout(output):
            injected_inference.main()

        create_factory.return_value.create_bundle.assert_called_once_with(
            configuration.model,
            ModelVariant.IRM,
            configuration.irm,
        )
        checkpoint_io_class.return_value.load.assert_called_once_with(
            irm_bundle,
            Path("irm.ckpt"),
        )
        self.assertIn("[irm] configured prompt", output.getvalue())

    @staticmethod
    def create_configuration():
        return SimpleNamespace(
            model=ModelSpec(
                provider="gpt2",
                profile="gpt2_base",
                weights_path=Path("base.ckpt"),
                maximum_sequence_length=128,
            ),
            irm=IRMSpec(
                source_layer=0,
                target_layers=(1,),
                checkpoint_path=Path("irm.ckpt"),
            ),
            inference=InferenceSpec(
                prompts=("configured prompt",),
            ),
        )


if __name__ == "__main__":
    unittest.main()
