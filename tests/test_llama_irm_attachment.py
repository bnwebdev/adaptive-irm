import unittest
from unittest.mock import Mock
from unittest.mock import patch

import torch
from transformers import LlamaConfig
from transformers import LlamaForCausalLM

from configuration import IRMSpec
from configuration import ModelSpec
from model_factory import LlamaProvider
from model_factory import ModelFactory
from model_factory import ModelRegistry
from model_factory import ModelVariant
from model_factory.llama_injection_controller import (
    LlamaInjectionController,
)
from model_profiles import ResolvedModelProfile


class LlamaIRMAttachmentTest(unittest.TestCase):
    def setUp(self):
        self.profile = ResolvedModelProfile(
            provider="llama",
            name="tiny",
            model_id="unused",
            tokenizer_id="unused",
            architecture_overrides={
                "hidden_size": 8,
                "num_hidden_layers": 3,
                "max_position_embeddings": 16,
            },
        )
        self.provider = LlamaProvider(Mock())

    def create_model(self) -> LlamaForCausalLM:
        configuration = LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=16,
            attention_dropout=0.0,
        )
        return LlamaForCausalLM(configuration)

    def test_disabled_irm_bundle_matches_seeded_base_bundle(self):
        torch.manual_seed(17)
        base_model = self.create_model()
        torch.manual_seed(17)
        irm_model = self.create_model()
        tokenizer = Mock(name="tokenizer")

        with (
            patch.object(
                self.provider,
                "create_tokenizer",
                return_value=tokenizer,
            ),
            patch.object(
                self.provider,
                "create_base_model",
                side_effect=[base_model, irm_model],
            ),
            patch.object(
                self.provider,
                "resolve_profile",
                return_value=self.profile,
            ),
        ):
            registry = ModelRegistry()
            registry.register("llama", self.provider)
            factory = ModelFactory(registry)
            model_spec = ModelSpec(
                provider="llama",
                profile="tiny",
            )
            base_bundle = factory.create_bundle(
                model_spec,
                ModelVariant.BASE,
            )
            irm_bundle = factory.create_bundle(
                model_spec,
                ModelVariant.IRM,
                IRMSpec(
                    source_layer=0,
                    target_layers=(1, 2),
                    size_modifier=2,
                ),
            )

        base_bundle.model.eval()
        irm_bundle.model.eval()
        irm_bundle.injection.disable()
        input_ids = torch.tensor([[1, 2, 3, 4]])

        with torch.no_grad():
            base_logits = base_bundle.model(
                input_ids=input_ids,
            ).logits
            irm_logits = irm_bundle.model(
                input_ids=input_ids,
            ).logits

        torch.testing.assert_close(
            irm_logits,
            base_logits,
            rtol=0,
            atol=0,
        )
        self.assertTrue(
            any(
                key.startswith("model.irm.network.")
                for key in irm_bundle.model.state_dict()
            )
        )
        self.assertFalse(
            hasattr(base_bundle.model.model, "irm")
        )

    def test_forward_applies_deltas_only_to_target_layers(self):
        model = self.create_model()
        handle = self.provider.attach_irm(
            model,
            self.profile,
            IRMSpec(
                source_layer=0,
                target_layers=(1, 2),
                size_modifier=2,
            ),
        )

        with patch.object(
            handle.module,
            "apply_delta",
            wraps=handle.module.apply_delta,
        ) as apply_delta:
            model(input_ids=torch.tensor([[1, 2, 3]]))

        self.assertEqual(
            [
                call_arguments.args[0]
                for call_arguments in apply_delta.call_args_list
            ],
            [1, 2],
        )

    def test_adaptive_attachment_propagates_dimension_and_uses_signals(self):
        model = self.create_model()
        handle = self.provider.attach_irm(
            model,
            self.profile,
            IRMSpec(
                source_layer=0,
                target_layers=(1,),
                size_modifier=2,
                signal_dimension=2,
            ),
        )

        self.assertEqual(handle.module.signal_dimension, 2)
        self.assertEqual(handle.module.network[0].in_features, 10)
        with handle.use_context_signals(
            torch.tensor([[0.2, 0.8]])
        ):
            output = model(input_ids=torch.tensor([[1, 2, 3]]))

        self.assertEqual(output.logits.shape, torch.Size([1, 3, 32]))
        self.assertEqual(
            handle.module.diagnostics()["latest_deltas"].shape,
            torch.Size([1, 3, 8, 1]),
        )
        self.assertIsNone(
            handle.module.diagnostics()["context_signals"]
        )

    def test_attachment_rejects_invalid_and_empty_layers(self):
        with self.assertRaisesRegex(
            ValueError,
            r"^Layer index 3 is outside the valid range \[0, 3\)$",
        ):
            self.provider.attach_irm(
                self.create_model(),
                self.profile,
                IRMSpec(
                    source_layer=3,
                    target_layers=(1,),
                ),
            )

        with self.assertRaisesRegex(
            ValueError,
            "^IRM target layers must not be empty$",
        ):
            self.provider.attach_irm(
                self.create_model(),
                self.profile,
                IRMSpec(
                    source_layer=0,
                    target_layers=(),
                ),
            )

        with self.assertRaisesRegex(
            ValueError,
            r"^Layer index 4 is outside the valid range \[0, 3\)$",
        ):
            self.provider.attach_irm(
                self.create_model(),
                self.profile,
                IRMSpec(
                    source_layer=0,
                    target_layers=(4,),
                ),
            )

    def test_controller_requires_source_residual_capture(self):
        injection_module = Mock()
        controller = LlamaInjectionController(
            injection_module
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "^Llama source residual was not captured$",
        ):
            controller.compute_from_attention(
                Mock(),
                (),
                torch.zeros(1, 2, 8),
            )

    def test_target_before_source_fails_before_using_stale_deltas(self):
        model = self.create_model()
        handle = self.provider.attach_irm(
            model,
            self.profile,
            IRMSpec(
                source_layer=2,
                target_layers=(1,),
            ),
        )
        handle.module.compute(torch.randn(1, 3, 8))

        with self.assertRaisesRegex(
            RuntimeError,
            r"^IRM\.compute\(\) must run before a delta is applied$",
        ):
            model(input_ids=torch.tensor([[1, 2, 3]]))

    def test_detach_removes_hooks_idempotently(self):
        model = self.create_model()
        handle = self.provider.attach_irm(
            model,
            self.profile,
            IRMSpec(
                source_layer=0,
                target_layers=(1,),
            ),
        )

        self.assertTrue(model._forward_pre_hooks)
        self.assertTrue(
            model.model.layers[0]._forward_pre_hooks
        )
        self.assertTrue(
            model.model.layers[0].self_attn._forward_hooks
        )
        self.assertTrue(
            model.model.layers[1]
            .post_attention_layernorm
            ._forward_pre_hooks
        )

        handle.detach()
        handle.detach()

        self.assertFalse(model._forward_pre_hooks)
        self.assertFalse(
            model.model.layers[0]._forward_pre_hooks
        )
        self.assertFalse(
            model.model.layers[0].self_attn._forward_hooks
        )
        self.assertFalse(
            model.model.layers[1]
            .post_attention_layernorm
            ._forward_pre_hooks
        )


if __name__ == "__main__":
    unittest.main()
