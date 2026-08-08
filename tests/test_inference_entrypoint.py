import argparse
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY
from unittest.mock import Mock
from unittest.mock import patch

import injected_inference
from configuration import ConfigurationError
from configuration import GenerationRequest
from configuration import InferenceSpec
from configuration import IRMSpec
from configuration import ModelSpec
from inference import ComparisonResult
from inference import GenerationResult
from inference.resolve_generation_requests import (
    resolve_generation_requests,
)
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
                    "--signals",
                    "0.2,0.8",
                    "--signals",
                    "0.9,0.1",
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
            self.assertEqual(
                arguments.signal_vectors,
                ["0.2,0.8", "0.9,0.1"],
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
            signal_vectors=None,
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
        generated_requests = (
            inference_runner_class.return_value.generate.call_args.args[1]
        )
        self.assertEqual(
            generated_requests,
            (GenerationRequest("CLI prompt"),),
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
            signal_vectors=None,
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
            {
                "latest_layer_diagnostics": {
                    1: {
                        "delta_norm": 2.0,
                        "hidden_state_norm": 4.0,
                        "delta_to_hidden_ratio": 0.5,
                    }
                }
            },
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
        self.assertIn(
            "[irm-diagnostics] layer 1: delta_norm=2, "
            "hidden_state_norm=4, ratio=0.5",
            output.getvalue(),
        )
        self.assertEqual(
            checkpoint_io_class.return_value.load.call_count,
            2,
        )

    @patch("injected_inference.write_comparison_results_csv")
    @patch("injected_inference.load_generation_requests_from_csv")
    @patch("injected_inference.torch.cuda.is_available")
    @patch("injected_inference.InferenceRunner")
    @patch("injected_inference.CheckpointIO")
    @patch("injected_inference.create_model_factory")
    @patch("injected_inference.load_experiment_config")
    @patch("injected_inference.parse_inference_arguments")
    def test_compare_mode_loads_dataset_and_writes_csv_without_console(
        self,
        parse_arguments,
        load_configuration,
        create_factory,
        checkpoint_io_class,
        inference_runner_class,
        cuda_available,
        load_dataset_requests,
        write_comparison_results,
    ):
        requests = (
            GenerationRequest("First", (1.0, 0.0)),
            GenerationRequest("Second", (0.0, 1.0)),
        )
        configuration = self.create_configuration(
            signal_dimension=2,
            inference_spec=InferenceSpec(
                dataset_path=Path("datasets/comparison.csv"),
            ),
        )
        configuration.output.console = False
        configuration.output.file_path = Path("runs/comparison.csv")
        parse_arguments.return_value = argparse.Namespace(
            configuration_path=Path("adaptive.yaml"),
            variant="compare",
            prompts=None,
            signal_vectors=None,
        )
        load_configuration.return_value = configuration
        load_dataset_requests.return_value = requests
        create_factory.return_value.create_bundle.side_effect = [
            Mock(),
            Mock(),
        ]
        comparisons = [Mock(), Mock()]
        inference_runner_class.return_value.compare.return_value = comparisons
        cuda_available.return_value = False

        output = io.StringIO()
        with redirect_stdout(output):
            injected_inference.main()

        self.assertIn(
            "[inference] Starting compare inference for 2 requests on cpu.",
            output.getvalue(),
        )
        self.assertIn(
            "[inference] Wrote 2 comparison rows to runs/comparison.csv.",
            output.getvalue(),
        )
        load_dataset_requests.assert_called_once_with(
            dataset_path=Path("datasets/comparison.csv"),
            signal_columns=("signal_0", "signal_1"),
            signal_dimension=2,
        )
        inference_runner_class.return_value.compare.assert_called_once_with(
            ANY,
            ANY,
            requests,
            configuration.inference,
            ANY,
            injected_inference.report_inference_progress,
        )
        write_comparison_results.assert_called_once_with(
            output_path=Path("runs/comparison.csv"),
            comparisons=comparisons,
            requests=requests,
            signal_columns=("signal_0", "signal_1"),
        )

    @patch("injected_inference.load_experiment_config")
    @patch("injected_inference.parse_inference_arguments")
    def test_file_output_requires_compare_variant(
        self,
        parse_arguments,
        load_configuration,
    ):
        configuration = self.create_configuration()
        configuration.output.file_path = Path("runs/output.csv")
        parse_arguments.return_value = argparse.Namespace(
            configuration_path=Path("experiment.yaml"),
            variant="base",
            prompts=None,
            signal_vectors=None,
        )
        load_configuration.return_value = configuration

        with self.assertRaisesRegex(
            ValueError,
            r"output\.file requires --variant compare",
        ):
            injected_inference.main()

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
            signal_vectors=None,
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

    @patch("injected_inference.torch.cuda.is_available")
    @patch("injected_inference.InferenceRunner")
    @patch("injected_inference.CheckpointIO")
    @patch("injected_inference.create_model_factory")
    @patch("injected_inference.load_experiment_config")
    @patch("injected_inference.parse_inference_arguments")
    def test_irm_mode_uses_configured_adaptive_requests(
        self,
        parse_arguments,
        load_configuration,
        create_factory,
        checkpoint_io_class,
        inference_runner_class,
        cuda_available,
    ):
        adaptive_requests = (
            GenerationRequest("first", (0.2, 0.8)),
            GenerationRequest("second", (0.9, 0.1)),
        )
        configuration = self.create_configuration(
            signal_dimension=2,
            inference_spec=InferenceSpec(requests=adaptive_requests),
        )
        parse_arguments.return_value = argparse.Namespace(
            configuration_path=Path("adaptive.yaml"),
            variant="irm",
            prompts=None,
            signal_vectors=None,
        )
        load_configuration.return_value = configuration
        irm_bundle = Mock()
        create_factory.return_value.create_bundle.return_value = irm_bundle
        inference_runner_class.return_value.generate.return_value = []
        cuda_available.return_value = False

        injected_inference.main()

        inference_runner_class.return_value.generate.assert_called_once_with(
            irm_bundle,
            adaptive_requests,
            configuration.inference,
            ANY,
            injected_inference.report_inference_progress,
        )

    def test_adaptive_cli_pairs_prompts_and_signals(self):
        requests = resolve_generation_requests(
            inference_spec=InferenceSpec(),
            command_prompts=("first", "second"),
            command_signal_vectors=("0.2,0.8", "0.9,0.1"),
            signal_dimension=2,
            variant=ModelVariant.IRM,
        )

        self.assertEqual(
            requests,
            (
                GenerationRequest("first", (0.2, 0.8)),
                GenerationRequest("second", (0.9, 0.1)),
            ),
        )

    def test_adaptive_cli_requires_positionally_paired_signals(self):
        with self.assertRaisesRegex(
            ValueError,
            "received 2 prompts and 1 signal vectors",
        ):
            resolve_generation_requests(
                inference_spec=InferenceSpec(),
                command_prompts=("first", "second"),
                command_signal_vectors=("0.2,0.8",),
                signal_dimension=2,
                variant=ModelVariant.IRM,
            )

    def test_cli_signals_require_prompts(self):
        with self.assertRaisesRegex(
            ValueError,
            "--signals requires at least one --prompt",
        ):
            resolve_generation_requests(
                inference_spec=InferenceSpec(),
                command_prompts=None,
                command_signal_vectors=("0.2,0.8",),
                signal_dimension=2,
                variant=ModelVariant.IRM,
            )

    def test_cli_signal_values_name_failing_request(self):
        invalid_values = (
            ("0.2,bad", "numeric values"),
            ("0.2", "exactly 2 values"),
            ("nan,0.2", "finite values"),
            ("1.1,0.2", "between 0 and 1"),
        )
        for signal_vector, error_pattern in invalid_values:
            with self.subTest(signal_vector=signal_vector):
                with self.assertRaisesRegex(
                    ConfigurationError,
                    f"CLI request 0 --signals.*{error_pattern}",
                ):
                    resolve_generation_requests(
                        inference_spec=InferenceSpec(),
                        command_prompts=("prompt",),
                        command_signal_vectors=(signal_vector,),
                        signal_dimension=2,
                        variant=ModelVariant.IRM,
                    )

    def test_base_inference_rejects_configured_or_cli_signals(self):
        with self.assertRaisesRegex(
            ValueError,
            "Base inference request 0 must not contain context signals",
        ):
            resolve_generation_requests(
                inference_spec=InferenceSpec(
                    requests=(GenerationRequest("prompt", (0.5,)),)
                ),
                command_prompts=None,
                command_signal_vectors=None,
                signal_dimension=1,
                variant=ModelVariant.BASE,
            )

        with self.assertRaisesRegex(
            ValueError,
            "Base inference does not accept --signals",
        ):
            resolve_generation_requests(
                inference_spec=InferenceSpec(),
                command_prompts=("prompt",),
                command_signal_vectors=("0.5",),
                signal_dimension=1,
                variant=ModelVariant.BASE,
            )

    def test_zero_signal_cli_prompt_compatibility(self):
        requests = resolve_generation_requests(
            inference_spec=InferenceSpec(),
            command_prompts=("prompt",),
            command_signal_vectors=None,
            signal_dimension=0,
            variant=ModelVariant.IRM,
        )

        self.assertEqual(requests, (GenerationRequest("prompt"),))

        base_requests = resolve_generation_requests(
            inference_spec=InferenceSpec(),
            command_prompts=("base prompt",),
            command_signal_vectors=None,
            signal_dimension=3,
            variant=ModelVariant.BASE,
        )
        self.assertEqual(
            base_requests,
            (GenerationRequest("base prompt"),),
        )

    @staticmethod
    def create_configuration(
        signal_dimension=0,
        inference_spec=None,
    ):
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
                signal_dimension=signal_dimension,
            ),
            inference=(
                inference_spec
                if inference_spec is not None
                else InferenceSpec(
                    prompts=("configured prompt",),
                )
            ),
            data=SimpleNamespace(
                signal_columns=tuple(
                    f"signal_{signal_index}"
                    for signal_index in range(signal_dimension)
                ),
            ),
            output=SimpleNamespace(
                enable_irm_logging=True,
                console=True,
                file_path=None,
            ),
        )


if __name__ == "__main__":
    unittest.main()
