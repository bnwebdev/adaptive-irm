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
        self.assertEqual(configuration.inference.prompts, ("Example prompt",))
        with self.assertRaises(FrozenInstanceError):
            configuration.runtime.devices = 2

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
