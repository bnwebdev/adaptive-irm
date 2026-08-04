import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

from configuration import ConfigurationError
from configuration import GenerationRequest
from configuration import validate_context_signals


class ContextSignalsTest(unittest.TestCase):
    def test_validator_normalizes_numeric_values(self):
        self.assertEqual(
            validate_context_signals(
                [0, 0.25, 1],
                expected_dimension=3,
                location="test.signals",
            ),
            (0.0, 0.25, 1.0),
        )

    def test_validator_rejects_wrong_dimension(self):
        with self.assertRaisesRegex(
            ConfigurationError,
            r"test\.signals must contain exactly 2 values; received 1",
        ):
            validate_context_signals(
                [0.5],
                expected_dimension=2,
                location="test.signals",
            )

    def test_validator_rejects_non_numeric_and_boolean_values(self):
        float_compatible_object = MagicMock()
        float_compatible_object.__float__.return_value = 0.5
        for value in (True, "0.5", None, float_compatible_object):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ConfigurationError,
                    r"test\.signals must contain only numeric values",
                ):
                    validate_context_signals(
                        [value],
                        expected_dimension=1,
                        location="test.signals",
                    )

    def test_validator_rejects_non_finite_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ConfigurationError,
                    r"test\.signals must contain only finite values",
                ):
                    validate_context_signals(
                        [value],
                        expected_dimension=1,
                        location="test.signals",
                    )

    def test_validator_rejects_values_outside_inclusive_range(self):
        for value in (-0.01, 1.01):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ConfigurationError,
                    r"test\.signals values must be between 0 and 1 inclusive",
                ):
                    validate_context_signals(
                        [value],
                        expected_dimension=1,
                        location="test.signals",
                    )

    def test_generation_request_is_immutable_and_normalizes_signals(self):
        request = GenerationRequest("Assess.", (0, 0.5))

        self.assertEqual(request.context_signals, (0.0, 0.5))
        with self.assertRaises(FrozenInstanceError):
            request.prompt = "Changed"

    def test_generation_request_rejects_empty_prompt(self):
        with self.assertRaisesRegex(
            ConfigurationError,
            "generation request prompt must be a non-empty string",
        ):
            GenerationRequest(" ")

    def test_generation_request_requires_signal_tuple(self):
        with self.assertRaisesRegex(
            ConfigurationError,
            "generation request context_signals must be a tuple",
        ):
            GenerationRequest("Assess.", [0.5])


if __name__ == "__main__":
    unittest.main()
