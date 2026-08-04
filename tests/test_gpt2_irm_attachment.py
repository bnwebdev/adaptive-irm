import unittest
from unittest.mock import Mock
from unittest.mock import patch

import torch
from transformers import GPT2Config
from transformers import GPT2LMHeadModel

from configuration import IRMSpec
from configuration import ModelSpec
from model_factory import GPT2Provider
from model_factory import ModelFactory
from model_factory import ModelRegistry
from model_factory import ModelVariant
from model_factory.gpt2_injection_controller import (
    GPT2InjectionController,
)
from model_profiles import ResolvedModelProfile


class GPT2IRMAttachmentTest(unittest.TestCase):
    def setUp(self):
        self.profile = ResolvedModelProfile(
            provider="gpt2",
            name="tiny",
            model_id="unused",
            tokenizer_id="unused",
            architecture_overrides={
                "hidden_size": 8,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
                "vocab_size": 32,
            },
        )
        self.provider = GPT2Provider(Mock())

    def create_model(self) -> GPT2LMHeadModel:
        configuration = GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=8,
            n_layer=3,
            n_head=2,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            eos_token_id=31,
            pad_token_id=31,
        )
        return GPT2LMHeadModel(configuration)

    def test_disabled_irm_bundle_matches_seeded_base_bundle(self):
        torch.manual_seed(23)
        base_model = self.create_model()
        torch.manual_seed(23)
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
            registry.register("gpt2", self.provider)
            factory = ModelFactory(registry)
            model_spec = ModelSpec(
                provider="gpt2",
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
                key.startswith("transformer.irm.network.")
                for key in irm_bundle.model.state_dict()
            )
        )
        self.assertFalse(
            hasattr(base_bundle.model.transformer, "irm")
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

    def test_source_layer_can_also_be_a_target(self):
        model = self.create_model()
        handle = self.provider.attach_irm(
            model,
            self.profile,
            IRMSpec(
                source_layer=1,
                target_layers=(1,),
                size_modifier=2,
            ),
        )

        model(input_ids=torch.tensor([[1, 2, 3]]))

        self.assertEqual(
            handle.module.diagnostics()["latest_deltas"].shape,
            torch.Size([1, 3, 8, 1]),
        )

    def test_generation_with_cache_runs_incremental_forwards(self):
        model = self.create_model()
        handle = self.provider.attach_irm(
            model,
            self.profile,
            IRMSpec(
                source_layer=0,
                target_layers=(1,),
                size_modifier=2,
            ),
        )
        model.eval()

        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=torch.tensor([[1, 2, 3]]),
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
            )

        self.assertEqual(generated_ids.shape, torch.Size([1, 5]))
        self.assertEqual(
            handle.module.diagnostics()["latest_deltas"].shape[1],
            1,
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
        controller = GPT2InjectionController(
            injection_module
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "^GPT-2 source residual was not captured$",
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
            model.transformer.h[0]._forward_pre_hooks
        )
        self.assertTrue(
            model.transformer.h[0].attn._forward_hooks
        )
        self.assertTrue(
            model.transformer.h[1].ln_2._forward_pre_hooks
        )

        handle.detach()
        handle.detach()

        self.assertFalse(model._forward_pre_hooks)
        self.assertFalse(
            model.transformer.h[0]._forward_pre_hooks
        )
        self.assertFalse(
            model.transformer.h[0].attn._forward_hooks
        )
        self.assertFalse(
            model.transformer.h[1].ln_2._forward_pre_hooks
        )


if __name__ == "__main__":
    unittest.main()
