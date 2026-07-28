import unittest
from unittest.mock import Mock

import torch

from injection import FeedForwardIRM
from injection import InjectionHandle


class InjectionHandleTest(unittest.TestCase):
    def setUp(self):
        self.module = FeedForwardIRM(
            hidden_size=4,
            target_layers=[1, 3],
            size_modifier=2,
        )
        self.handle = InjectionHandle(self.module)

    def test_compute_and_apply_delta_preserve_expected_tensor_shapes(self):
        source_hidden_states = torch.randn(2, 5, 4)
        target_hidden_states = torch.randn(2, 5, 4)

        self.module.compute(source_hidden_states)
        result = self.module.apply_delta(3, target_hidden_states)

        self.assertEqual(
            self.module.latest_deltas.shape,
            (2, 5, 4, 2),
        )
        self.assertEqual(result.shape, target_hidden_states.shape)
        self.assertIs(
            self.handle.diagnostics()["latest_deltas"],
            self.module.latest_deltas,
        )

    def test_disabled_application_returns_exact_original_tensor(self):
        hidden_states = torch.randn(2, 5, 4)

        self.handle.disable()
        result = self.module.apply_delta(1, hidden_states)

        self.assertIs(result, hidden_states)

    def test_apply_delta_before_compute_raises_required_error(self):
        with self.assertRaisesRegex(
            RuntimeError,
            r"^IRM\.compute\(\) must run before a delta is applied$",
        ):
            self.module.apply_delta(1, torch.randn(2, 5, 4))

    def test_clear_cached_deltas_removes_previous_forward_state(self):
        self.module.compute(torch.randn(2, 5, 4))

        self.module.clear_cached_deltas()

        self.assertIsNone(self.module.latest_deltas)

    def test_apply_delta_rejects_non_target_layer(self):
        self.module.compute(torch.randn(2, 5, 4))

        with self.assertRaisesRegex(
            ValueError,
            "^Layer 2 is not an IRM target layer$",
        ):
            self.module.apply_delta(2, torch.randn(2, 5, 4))

    def test_apply_delta_rejects_hidden_state_shape_mismatch(self):
        self.module.compute(torch.randn(2, 5, 4))

        with self.assertRaisesRegex(
            RuntimeError,
            "^IRM delta shape does not match hidden-state shape$",
        ):
            self.module.apply_delta(1, torch.randn(1, 5, 4))

    def test_pytorch_module_apply_traversal_remains_available(self):
        visited_modules = []

        result = self.module.apply(visited_modules.append)

        self.assertIs(result, self.module)
        self.assertIn(self.module, visited_modules)
        self.assertIn(self.module.network, visited_modules)

    def test_handle_parameters_are_exactly_module_parameters(self):
        self.assertEqual(
            [id(parameter) for parameter in self.handle.parameters()],
            [id(parameter) for parameter in self.module.parameters()],
        )

    def test_handle_enable_and_detach_delegate(self):
        detach_callback = Mock()
        handle = InjectionHandle(
            self.module,
            detach_callback=detach_callback,
        )

        handle.disable()
        handle.enable()
        handle.detach()

        self.assertTrue(self.module.enabled)
        detach_callback.assert_called_once_with()

    def test_legacy_network_keys_load_strictly(self):
        current_state_dictionary = self.module.state_dict()
        legacy_state_dictionary = {
            key.replace("network.", "basic_forward."): value
            for key, value in current_state_dictionary.items()
        }

        load_result = self.module.load_state_dict(
            legacy_state_dictionary,
            strict=True,
        )

        self.assertEqual(load_result.missing_keys, [])
        self.assertEqual(load_result.unexpected_keys, [])


if __name__ == "__main__":
    unittest.main()
