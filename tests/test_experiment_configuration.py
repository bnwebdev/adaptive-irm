import copy
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

import yaml

from configuration import ConfigurationError
from configuration import ExperimentConfig
from configuration import load_experiment_config


class ExperimentConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.configuration = {
            "model": {
                "provider": "llama",
                "profile": "llama-2-7b-chat",
                "weights_path": "weights/base.ckpt",
            },
            "irm": {
                "source_layer": 0,
                "target_layers": [1, 2],
                "checkpoint_path": "weights/irm.ckpt",
            },
            "data": {
                "directory": "datasets/example",
                "name": "example",
            },
            "training": {},
            "inference": {"prompts": ["Example prompt"]},
            "runtime": {},
            "output": {
                "root_directory": "runs",
                "experiment_name": "example",
            },
        }

    def write_and_load(self, configuration):
        with tempfile.TemporaryDirectory() as temporary_directory:
            configuration_path = Path(temporary_directory) / "experiment.yaml"
            configuration_path.write_text(
                yaml.safe_dump(configuration),
                encoding="utf-8",
            )
            return load_experiment_config(configuration_path)

    def assert_configuration_error(self, configuration, expected_message):
        with self.assertRaisesRegex(ConfigurationError, expected_message):
            self.write_and_load(configuration)

    def test_minimal_example_loads_with_defaults(self):
        example_path = Path("configs/experiment.example.yaml")

        configuration = load_experiment_config(example_path)

        self.assertIsInstance(configuration, ExperimentConfig)
        self.assertEqual(configuration.model.provider, "llama")
        self.assertIsNone(configuration.model.maximum_sequence_length)
        self.assertEqual(configuration.runtime.devices, 1)
        self.assertIsNone(configuration.irm)
        self.assertIsNone(configuration.training)

    def test_gpt2_example_loads_as_complete_workflow_configuration(self):
        configuration = load_experiment_config(
            Path("configs/gpt2.example.yaml")
        )

        self.assertEqual(configuration.model.provider, "gpt2")
        self.assertEqual(configuration.model.profile, "gpt2_base")
        self.assertEqual(
            configuration.model.maximum_sequence_length,
            128,
        )
        self.assertEqual(configuration.irm.target_layers, (1,))
        self.assertEqual(configuration.data.name, "example")
        self.assertIsNotNone(configuration.training)
        self.assertEqual(configuration.inference.max_new_tokens, 64)

    def test_gpt2_anger_experiment_loads_with_paper_informed_settings(self):
        configuration = load_experiment_config(
            Path("configs/gpt2_anger_60k_all_layers.yaml")
        )

        self.assertEqual(configuration.model.provider, "gpt2")
        self.assertEqual(configuration.model.maximum_sequence_length, 128)
        self.assertEqual(configuration.irm.source_layer, 0)
        self.assertEqual(configuration.irm.target_layers, tuple(range(12)))
        self.assertEqual(configuration.irm.size_modifier, 3)
        self.assertEqual(configuration.data.name, "anger_60k")
        self.assertEqual(configuration.data.batch_size, 2)
        self.assertEqual(configuration.training.epochs, 15)
        self.assertEqual(configuration.training.learning_rate, 1e-4)
        self.assertEqual(configuration.training.learning_rate_gamma, 0.85)
        self.assertEqual(
            configuration.training.gradient_accumulation_steps,
            4,
        )
        self.assertFalse(configuration.inference.do_sample)
        self.assertEqual(configuration.runtime.seed, 42)

    def test_all_sections_load_into_immutable_configuration(self):
        configuration = self.write_and_load(self.configuration)

        self.assertEqual(configuration.irm.target_layers, (1, 2))
        self.assertEqual(configuration.irm.signal_dimension, 0)
        self.assertEqual(configuration.data.signal_columns, ())
        self.assertFalse(configuration.data.signal_stratification.enabled)
        self.assertEqual(configuration.inference.prompts, ("Example prompt",))
        self.assertEqual(configuration.inference.requests, ())
        self.assertIsNone(configuration.inference.dataset_path)
        self.assertTrue(configuration.output.console)
        self.assertIsNone(configuration.output.file_path)
        with self.assertRaises(FrozenInstanceError):
            configuration.runtime.devices = 2

    def test_checked_in_configurations_keep_zero_signal_defaults(self):
        configuration_paths = (
            Path("configs/experiment.example.yaml"),
            Path("configs/training.example.yaml"),
            Path("configs/gpt2.example.yaml"),
            Path("configs/gpt2_anger_60k_all_layers.yaml"),
        )
        for configuration_path in configuration_paths:
            with self.subTest(configuration_path=configuration_path):
                configuration = load_experiment_config(configuration_path)

                if configuration.irm is not None:
                    self.assertEqual(configuration.irm.signal_dimension, 0)
                if configuration.data is not None:
                    self.assertEqual(configuration.data.signal_columns, ())
                    self.assertFalse(
                        configuration.data.signal_stratification.enabled
                    )

    def test_adaptive_configuration_loads_typed_signal_contracts(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["signal_dimension"] = 3
        configuration["data"]["signal_columns"] = [
            "flood",
            "wildfire",
            "hurricane",
        ]
        configuration["data"]["signal_stratification"] = {"enabled": True}
        configuration["inference"] = {
            "requests": [
                {
                    "prompt": "Assess the conditions.",
                    "signals": [0.8, 0, 0.3],
                }
            ]
        }

        loaded_configuration = self.write_and_load(configuration)

        self.assertEqual(loaded_configuration.irm.signal_dimension, 3)
        self.assertEqual(
            loaded_configuration.data.signal_columns,
            ("flood", "wildfire", "hurricane"),
        )
        self.assertTrue(
            loaded_configuration.data.signal_stratification.enabled
        )
        request = loaded_configuration.inference.requests[0]
        self.assertEqual(request.prompt, "Assess the conditions.")
        self.assertEqual(request.context_signals, (0.8, 0.0, 0.3))

    def test_checked_in_adaptive_example_loads_end_to_end_contract(self):
        configuration = load_experiment_config(
            Path("configs/adaptive_irm.example.yaml")
        )

        self.assertEqual(configuration.model.provider, "gpt2")
        self.assertEqual(configuration.irm.signal_dimension, 3)
        self.assertEqual(
            configuration.data.signal_columns,
            (
                "context_signal_a",
                "context_signal_b",
                "context_signal_c",
            ),
        )
        self.assertTrue(
            configuration.data.signal_stratification.enabled
        )
        self.assertEqual(len(configuration.inference.requests), 2)
        self.assertEqual(
            configuration.inference.requests[0].context_signals,
            (0.8, 0.0, 0.3),
        )

    def test_invalid_signal_dimensions_are_rejected(self):
        for value in (-1, True, "3", 1.5):
            with self.subTest(value=value):
                configuration = copy.deepcopy(self.configuration)
                configuration["irm"]["signal_dimension"] = value

                self.assert_configuration_error(
                    configuration,
                    r"irm\.signal_dimension must be a non-negative integer",
                )

    def test_invalid_signal_column_declarations_are_rejected(self):
        invalid_declarations = (
            "flood",
            ["flood", ""],
            ["flood", 3],
            ["flood", "flood"],
            ["flood", " flood "],
        )
        for declaration in invalid_declarations:
            with self.subTest(declaration=declaration):
                configuration = copy.deepcopy(self.configuration)
                configuration["data"]["signal_columns"] = declaration

                self.assert_configuration_error(
                    configuration,
                    r"data\.signal_columns",
                )

    def test_signal_column_count_must_match_signal_dimension(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["signal_dimension"] = 2
        configuration["data"]["signal_columns"] = ["flood"]

        self.assert_configuration_error(
            configuration,
            r"data\.signal_columns must contain exactly "
            r"irm\.signal_dimension \(2\) names; received 1",
        )

    def test_signal_columns_require_irm_section(self):
        configuration = copy.deepcopy(self.configuration)
        del configuration["irm"]
        configuration["data"]["signal_columns"] = ["flood"]

        self.assert_configuration_error(
            configuration,
            r"data\.signal_columns requires an irm section",
        )

    def test_signal_stratification_section_and_enabled_value_are_typed(self):
        invalid_values = (
            (None, r"data\.signal_stratification must be a mapping"),
            (True, r"data\.signal_stratification must be a mapping"),
            (
                {"enabled": 1},
                r"data\.signal_stratification\.enabled must be a boolean",
            ),
        )
        for value, expected_message in invalid_values:
            with self.subTest(value=value):
                configuration = copy.deepcopy(self.configuration)
                configuration["data"]["signal_stratification"] = value

                self.assert_configuration_error(configuration, expected_message)

    def test_signal_stratification_requires_positive_adaptive_contract(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["data"]["signal_stratification"] = {"enabled": True}

        self.assert_configuration_error(
            configuration,
            r"data\.signal_stratification\.enabled requires a positive "
            r"irm\.signal_dimension",
        )

    def test_signal_stratification_requires_irm_section(self):
        configuration = copy.deepcopy(self.configuration)
        del configuration["irm"]
        configuration["data"]["signal_stratification"] = {"enabled": True}

        self.assert_configuration_error(
            configuration,
            r"data\.signal_stratification\.enabled requires an irm section",
        )

    def test_prompts_and_requests_cannot_be_mixed(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["inference"]["requests"] = []

        self.assert_configuration_error(
            configuration,
            r"inference\.prompts, inference\.requests, and "
            r"inference\.dataset_path are mutually exclusive",
        )

    def test_dataset_path_loads_with_file_output(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["inference"] = {
            "dataset_path": "datasets/comparison.csv",
        }
        configuration["output"]["console"] = False
        configuration["output"]["file"] = "runs/comparison.csv"

        loaded_configuration = self.write_and_load(configuration)

        self.assertEqual(
            loaded_configuration.inference.dataset_path,
            Path("datasets/comparison.csv"),
        )
        self.assertFalse(loaded_configuration.output.console)
        self.assertEqual(
            loaded_configuration.output.file_path,
            Path("runs/comparison.csv"),
        )

    def test_dataset_path_is_mutually_exclusive_with_other_inputs(self):
        for input_name, input_value in (
            ("prompts", []),
            ("requests", []),
        ):
            with self.subTest(input_name=input_name):
                configuration = copy.deepcopy(self.configuration)
                configuration["inference"] = {
                    "dataset_path": "datasets/comparison.csv",
                    input_name: input_value,
                }

                self.assert_configuration_error(
                    configuration,
                    r"inference\.prompts, inference\.requests, and "
                    r"inference\.dataset_path are mutually exclusive",
                )

    def test_dataset_path_must_be_a_non_empty_path(self):
        for invalid_path in ("", " ", 3, True):
            with self.subTest(invalid_path=invalid_path):
                configuration = copy.deepcopy(self.configuration)
                configuration["inference"] = {
                    "dataset_path": invalid_path,
                }

                self.assert_configuration_error(
                    configuration,
                    r"inference\.dataset_path must be a non-empty path string",
                )

    def test_adaptive_dataset_path_requires_data_signal_columns(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["signal_dimension"] = 1
        del configuration["data"]
        configuration["inference"] = {
            "dataset_path": "datasets/comparison.csv",
        }

        self.assert_configuration_error(
            configuration,
            r"inference\.dataset_path with a positive "
            r"irm\.signal_dimension requires data\.signal_columns",
        )

    def test_output_console_and_file_destinations_are_validated(self):
        invalid_values = (
            (
                {"console": "false"},
                r"output\.console must be a boolean",
            ),
            (
                {"file": " "},
                r"output\.file must be a non-empty path string",
            ),
            (
                {"console": False},
                r"output must enable console or configure file",
            ),
        )
        for output_values, expected_message in invalid_values:
            with self.subTest(output_values=output_values):
                configuration = copy.deepcopy(self.configuration)
                configuration["output"].update(output_values)

                self.assert_configuration_error(
                    configuration,
                    expected_message,
                )

    def test_adaptive_dimension_rejects_prompt_only_inference(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["signal_dimension"] = 1
        configuration["data"]["signal_columns"] = ["flood"]

        self.assert_configuration_error(
            configuration,
            r"inference\.prompts is valid only when irm\.signal_dimension is 0",
        )

    def test_requests_require_irm_section(self):
        configuration = copy.deepcopy(self.configuration)
        del configuration["irm"]
        configuration["inference"] = {
            "requests": [{"prompt": "Assess.", "signals": []}]
        }

        self.assert_configuration_error(
            configuration,
            r"inference\.requests requires an irm section",
        )

    def test_requests_must_be_a_list(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["inference"] = {"requests": "request"}

        self.assert_configuration_error(
            configuration,
            r"inference\.requests must be a list",
        )

    def test_invalid_request_shapes_are_rejected(self):
        invalid_requests = (
            ("request", r"inference\.requests\[0\] must be a mapping"),
            (
                {"prompt": " ", "signals": [0.5]},
                r"inference\.requests\[0\]\.prompt must be a non-empty string",
            ),
            (
                {"prompt": "Assess."},
                r"inference\.requests\[0\]\.signals is required",
            ),
            (
                {"prompt": "Assess.", "signals": 0.5},
                r"inference\.requests\[0\]\.signals must be a list",
            ),
        )
        for request, expected_message in invalid_requests:
            with self.subTest(request=request):
                configuration = copy.deepcopy(self.configuration)
                configuration["inference"] = {"requests": [request]}

                self.assert_configuration_error(configuration, expected_message)

    def test_request_signal_dimension_must_match_irm(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["signal_dimension"] = 2
        configuration["data"]["signal_columns"] = ["flood", "wildfire"]
        configuration["inference"] = {
            "requests": [{"prompt": "Assess.", "signals": [0.5]}]
        }

        self.assert_configuration_error(
            configuration,
            r"inference\.requests\[0\]\.signals must contain exactly 2 values; "
            r"received 1",
        )

    def test_zero_signal_request_rejects_non_empty_signals(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["inference"] = {
            "requests": [{"prompt": "Assess.", "signals": [0.5]}]
        }

        self.assert_configuration_error(
            configuration,
            r"inference\.requests\[0\]\.signals must contain exactly 0 values; "
            r"received 1",
        )

    def test_invalid_request_signal_values_name_request_location(self):
        invalid_values = (True, "0.5", None, float("nan"), float("inf"), -0.1, 1.1)
        for invalid_value in invalid_values:
            with self.subTest(invalid_value=invalid_value):
                configuration = copy.deepcopy(self.configuration)
                configuration["irm"]["signal_dimension"] = 1
                configuration["data"]["signal_columns"] = ["flood"]
                configuration["inference"] = {
                    "requests": [
                        {"prompt": "Assess.", "signals": [invalid_value]}
                    ]
                }

                self.assert_configuration_error(
                    configuration,
                    r"inference\.requests\[0\]\.signals",
                )

    def test_missing_model_section_names_model(self):
        configuration = copy.deepcopy(self.configuration)
        del configuration["model"]

        self.assert_configuration_error(configuration, "section: model")

    def test_missing_output_section_names_output(self):
        configuration = copy.deepcopy(self.configuration)
        del configuration["output"]

        self.assert_configuration_error(configuration, "section: output")

    def test_empty_provider_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["model"]["provider"] = " "

        self.assert_configuration_error(
            configuration,
            r"model\.provider must be a non-empty string",
        )

    def test_empty_profile_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["model"]["profile"] = ""

        self.assert_configuration_error(
            configuration,
            r"model\.profile must be a non-empty string",
        )

    def test_model_maximum_sequence_length_accepts_null_or_positive_integer(self):
        for value in (None, 64):
            with self.subTest(value=value):
                configuration = copy.deepcopy(self.configuration)
                configuration["model"]["maximum_sequence_length"] = value

                loaded_configuration = self.write_and_load(configuration)

                self.assertEqual(
                    loaded_configuration.model.maximum_sequence_length,
                    value,
                )

    def test_invalid_model_maximum_sequence_lengths_are_rejected(self):
        for value in (0, -1, True, "128", 1.5):
            with self.subTest(value=value):
                configuration = copy.deepcopy(self.configuration)
                configuration["model"]["maximum_sequence_length"] = value

                self.assert_configuration_error(
                    configuration,
                    r"model\.maximum_sequence_length must be a positive "
                    r"integer or null",
                )

    def test_negative_source_layer_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["source_layer"] = -1

        self.assert_configuration_error(
            configuration,
            r"irm\.source_layer must be a non-negative integer",
        )

    def test_empty_target_layers_are_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["target_layers"] = []

        self.assert_configuration_error(
            configuration,
            r"irm\.target_layers must be a non-empty list",
        )

    def test_negative_target_layer_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["target_layers"] = [1, -2]

        self.assert_configuration_error(
            configuration,
            r"irm\.target_layers must contain only non-negative integers",
        )

    def test_duplicate_target_layers_are_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["irm"]["target_layers"] = [1, 1]

        self.assert_configuration_error(
            configuration,
            r"irm\.target_layers must not contain duplicates",
        )

    def test_non_positive_epochs_are_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["training"]["epochs"] = 0

        self.assert_configuration_error(
            configuration,
            r"training\.epochs must be a positive integer",
        )

    def test_non_positive_batch_size_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["data"]["batch_size"] = 0

        self.assert_configuration_error(
            configuration,
            r"data\.batch_size must be a positive integer",
        )

    def test_non_positive_device_count_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["runtime"]["devices"] = 0

        self.assert_configuration_error(
            configuration,
            r"runtime\.devices must be a positive integer",
        )

    def test_non_positive_node_count_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["runtime"]["number_of_nodes"] = 0

        self.assert_configuration_error(
            configuration,
            r"runtime\.number_of_nodes must be a positive integer",
        )

    def test_non_positive_learning_rate_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["training"]["learning_rate"] = 0

        self.assert_configuration_error(
            configuration,
            r"training\.learning_rate must be a positive number",
        )

    def test_zero_validation_interval_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["training"]["validation_check_interval"] = 0

        self.assert_configuration_error(
            configuration,
            r"training\.validation_check_interval must be greater than 0",
        )

    def test_validation_interval_above_one_is_rejected(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["training"]["validation_check_interval"] = 1.1

        self.assert_configuration_error(
            configuration,
            r"training\.validation_check_interval must be greater than 0",
        )


if __name__ == "__main__":
    unittest.main()
