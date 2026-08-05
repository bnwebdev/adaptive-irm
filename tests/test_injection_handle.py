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
        self.module.apply_delta(1, torch.randn(2, 5, 4))

        self.module.clear_cached_deltas()

        self.assertIsNone(self.module.latest_deltas)
        self.assertEqual(
            self.handle.diagnostics()["latest_layer_diagnostics"],
            {1: None, 3: None},
        )

    def test_applied_delta_reports_exact_detached_magnitude_values(self):
        hidden_states = torch.tensor(
            [[[3.0, 4.0, 0.0, 0.0]]],
            requires_grad=True,
        )
        layer_delta = torch.tensor([[[0.0, 0.0, 6.0, 8.0]]])
        self.module.latest_deltas = torch.stack(
            (layer_delta, torch.zeros_like(layer_delta)),
            dim=-1,
        ).requires_grad_()

        result = self.module.apply_delta(1, hidden_states)

        torch.testing.assert_close(result, hidden_states + layer_delta)
        self.assertEqual(
            self.handle.diagnostics()["latest_layer_diagnostics"],
            {
                1: {
                    "delta_norm": 10.0,
                    "hidden_state_norm": 5.0,
                    "delta_to_hidden_ratio": 2.0,
                },
                3: None,
            },
        )
        self.assertIsInstance(
            self.handle.diagnostics()["latest_layer_diagnostics"][1][
                "delta_norm"
            ],
            float,
        )
        result.sum().backward()
        torch.testing.assert_close(
            hidden_states.grad,
            torch.ones_like(hidden_states),
        )
        torch.testing.assert_close(
            self.module.latest_deltas.grad[..., 0],
            torch.ones_like(layer_delta),
        )

    def test_zero_hidden_norm_produces_finite_ratio(self):
        layer_delta = torch.ones(1, 1, 4)
        self.module.latest_deltas = torch.stack(
            (layer_delta, torch.zeros_like(layer_delta)),
            dim=-1,
        )

        self.module.apply_delta(1, torch.zeros(1, 1, 4))

        ratio = self.handle.diagnostics()[
            "latest_layer_diagnostics"
        ][1]["delta_to_hidden_ratio"]
        self.assertTrue(torch.isfinite(torch.tensor(ratio)).item())

    def test_layer_diagnostics_are_defensive_copies(self):
        self.module.compute(torch.randn(1, 1, 4))
        self.module.apply_delta(1, torch.randn(1, 1, 4))
        diagnostics = self.handle.diagnostics()

        diagnostics["latest_layer_diagnostics"][1]["delta_norm"] = -1.0

        self.assertNotEqual(
            self.handle.diagnostics()["latest_layer_diagnostics"][1][
                "delta_norm"
            ],
            -1.0,
        )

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

    def test_zero_signal_architecture_preserves_network_shapes_and_keys(self):
        self.assertEqual(self.module.network[0].weight.shape, (8, 4))
        self.assertEqual(
            list(self.module.state_dict()),
            [
                "network.0.weight",
                "network.0.bias",
                "network.2.weight",
                "network.2.bias",
                "network.4.weight",
                "network.4.bias",
                "network.6.weight",
                "network.6.bias",
                "network.8.weight",
                "network.8.bias",
            ],
        )

    def test_adaptive_input_appends_broadcast_context_signals(self):
        module = FeedForwardIRM(
            hidden_size=4,
            target_layers=[1],
            size_modifier=2,
            signal_dimension=2,
        )
        handle = InjectionHandle(module)
        source_hidden_states = torch.randn(2, 3, 4)
        context_signals = torch.tensor(
            [[0.1, 0.2], [0.8, 0.9]]
        )
        captured_inputs = []
        hook = module.network[0].register_forward_pre_hook(
            lambda _module, arguments: captured_inputs.append(
                arguments[0].detach().clone()
            )
        )

        with handle.use_context_signals(context_signals):
            module.compute(source_hidden_states)

        hook.remove()
        self.assertEqual(module.network[0].weight.shape, (8, 6))
        torch.testing.assert_close(
            captured_inputs[0][..., :4],
            source_hidden_states,
        )
        torch.testing.assert_close(
            captured_inputs[0][..., 4:],
            context_signals.unsqueeze(1).expand(2, 3, 2),
        )

    def test_different_signals_can_produce_different_deltas(self):
        module = FeedForwardIRM(
            hidden_size=2,
            target_layers=[1],
            size_modifier=1,
            signal_dimension=1,
        )
        handle = InjectionHandle(module)
        for parameter in module.parameters():
            torch.nn.init.constant_(parameter, 0.2)
        source_hidden_states = torch.ones(1, 2, 2)

        with handle.use_context_signals(torch.tensor([[0.0]])):
            module.compute(source_hidden_states)
            zero_signal_deltas = module.latest_deltas.detach().clone()
        with handle.use_context_signals(torch.tensor([[1.0]])):
            module.compute(source_hidden_states)
            one_signal_deltas = module.latest_deltas.detach().clone()

        self.assertFalse(
            torch.equal(zero_signal_deltas, one_signal_deltas)
        )

    def test_signal_connected_weights_receive_gradients(self):
        module = FeedForwardIRM(
            hidden_size=2,
            target_layers=[1],
            size_modifier=1,
            signal_dimension=2,
        )
        handle = InjectionHandle(module)
        for parameter in module.parameters():
            torch.nn.init.constant_(parameter, 0.2)

        with handle.use_context_signals(
            torch.tensor([[0.25, 0.75], [0.8, 0.1]])
        ):
            module.compute(torch.ones(2, 2, 2))
            module.latest_deltas.sum().backward()

        signal_weight_gradients = module.network[0].weight.grad[:, 2:]
        self.assertTrue(torch.count_nonzero(signal_weight_gradients))

    def test_adaptive_compute_requires_scoped_context_signals(self):
        module = FeedForwardIRM(
            hidden_size=4,
            target_layers=[1],
            signal_dimension=2,
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "requires context signals for the current operation",
        ):
            module.compute(torch.randn(1, 3, 4))

    def test_context_signal_scope_clears_on_normal_and_exceptional_exit(self):
        context_signals = torch.tensor([[0.2, 0.7]])
        module = FeedForwardIRM(
            hidden_size=4,
            target_layers=[1],
            signal_dimension=2,
        )
        handle = InjectionHandle(module)

        with handle.use_context_signals(context_signals):
            self.assertIs(
                handle.diagnostics()["context_signals"],
                context_signals,
            )
        self.assertIsNone(handle.diagnostics()["context_signals"])

        with self.assertRaisesRegex(RuntimeError, "scope failure"):
            with handle.use_context_signals(context_signals):
                raise RuntimeError("scope failure")
        self.assertIsNone(handle.diagnostics()["context_signals"])

    def test_nested_context_signal_scopes_restore_outer_signals(self):
        module = FeedForwardIRM(
            hidden_size=4,
            target_layers=[1],
            signal_dimension=1,
        )
        handle = InjectionHandle(module)
        outer_signals = torch.tensor([[0.2]])
        inner_signals = torch.tensor([[0.8]])

        with handle.use_context_signals(outer_signals):
            with handle.use_context_signals(inner_signals):
                self.assertIs(
                    handle.diagnostics()["context_signals"],
                    inner_signals,
                )
            self.assertIs(
                handle.diagnostics()["context_signals"],
                outer_signals,
            )
        self.assertIsNone(handle.diagnostics()["context_signals"])

    def test_context_signal_validation_rejects_invalid_tensors(self):
        module = FeedForwardIRM(
            hidden_size=4,
            target_layers=[1],
            signal_dimension=2,
        )
        handle = InjectionHandle(module)
        invalid_cases = (
            (torch.tensor([0.1, 0.2]), "rank 2"),
            (torch.tensor([[0.1]]), "dimension must be 2"),
            (torch.tensor([[True, False]]), "real numeric values"),
            (torch.tensor([[0.1, float("nan")]]), "finite values"),
            (torch.tensor([[0.1, float("inf")]]), "finite values"),
            (torch.tensor([[-0.1, 0.2]]), r"within \[0, 1\]"),
            (torch.tensor([[0.1, 1.1]]), r"within \[0, 1\]"),
        )

        for context_signals, error_pattern in invalid_cases:
            with self.subTest(context_signals=context_signals):
                with self.assertRaisesRegex(
                    (TypeError, ValueError),
                    error_pattern,
                ):
                    with handle.use_context_signals(context_signals):
                        pass

        with self.assertRaisesRegex(ValueError, r"received \(2, 2\)"):
            with handle.use_context_signals(torch.zeros(2, 2)):
                module.compute(torch.randn(1, 3, 4))

    def test_zero_signal_module_rejects_nonempty_signal_tensor(self):
        with self.assertRaisesRegex(
            ValueError,
            "context signal dimension must be 0",
        ):
            with self.handle.use_context_signals(torch.tensor([[1.0]])):
                pass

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
