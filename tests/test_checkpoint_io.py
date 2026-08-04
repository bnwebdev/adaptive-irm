import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import torch
from transformers import GPT2Config
from transformers import GPT2LMHeadModel
from transformers import LlamaConfig
from transformers import LlamaForCausalLM

from checkpoints import CheckpointIO
from checkpoints.find_injection_state_key_prefix import (
    find_injection_state_key_prefix,
)
from checkpoints.validate_checkpoint_for_variant import (
    validate_checkpoint_for_variant,
)
from checkpoints.validate_loaded_checkpoint_keys import (
    validate_loaded_checkpoint_keys,
)
from configuration import IRMSpec
from injection import FeedForwardIRM
from injection import InjectionHandle
from model_factory import GPT2Provider
from model_factory import LlamaProvider
from model_factory import ModelBundle
from model_factory import ModelVariant
from model_profiles import ResolvedModelProfile


class CheckpointIOTest(unittest.TestCase):
    def create_gpt2_bundle(
        self,
        variant: ModelVariant,
        signal_dimension: int = 0,
    ) -> ModelBundle:
        profile = ResolvedModelProfile(
            provider="gpt2",
            name="tiny",
            model_id="unused",
            tokenizer_id="unused",
            architecture_overrides={
                "hidden_size": 8,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "max_position_embeddings": 16,
                "vocab_size": 32,
            },
        )
        model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=32,
                n_positions=16,
                n_embd=8,
                n_layer=2,
                n_head=2,
            )
        )
        injection = None
        if variant == ModelVariant.IRM:
            injection = GPT2Provider(Mock()).attach_irm(
                model,
                profile,
                IRMSpec(
                    source_layer=0,
                    target_layers=(1,),
                    size_modifier=2,
                    signal_dimension=signal_dimension,
                ),
            )
        return ModelBundle(
            model=model,
            tokenizer=Mock(),
            profile=profile,
            variant=variant,
            maximum_sequence_length=16,
            injection=injection,
        )

    def create_llama_bundle(self) -> ModelBundle:
        profile = ResolvedModelProfile(
            provider="llama",
            name="tiny",
            model_id="unused",
            tokenizer_id="unused",
            architecture_overrides={
                "hidden_size": 8,
                "num_hidden_layers": 2,
                "max_position_embeddings": 16,
            },
        )
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=16,
            )
        )
        injection = LlamaProvider(Mock()).attach_irm(
            model,
            profile,
            IRMSpec(
                source_layer=0,
                target_layers=(1,),
                size_modifier=2,
            ),
        )
        return ModelBundle(
            model=model,
            tokenizer=Mock(),
            profile=profile,
            variant=ModelVariant.IRM,
            maximum_sequence_length=16,
            injection=injection,
        )

    @patch("checkpoints.checkpoint_io.torch.load")
    def test_load_accepts_wrapped_base_state_dictionary(
        self,
        load_checkpoint,
    ):
        model = Mock()
        model.load_state_dict.return_value = ([], [])
        bundle = Mock(
            model=model,
            variant=ModelVariant.BASE,
            injection=None,
        )
        load_checkpoint.return_value = {
            "state_dict": {"model.weight": "value"},
        }

        CheckpointIO().load(bundle, Path("base.ckpt"))

        load_checkpoint.assert_called_once_with(
            Path("base.ckpt"),
            map_location="cpu",
        )
        model.load_state_dict.assert_called_once_with(
            {"model.weight": "value"},
            strict=False,
        )

    @patch("checkpoints.checkpoint_io.torch.save")
    def test_save_preserves_state_dictionary_wrapper(
        self,
        save_checkpoint,
    ):
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory)
                / "nested"
                / "model.ckpt"
            )
            model = Mock()
            model.state_dict.return_value = {
                "model.weight": "value",
            }
            bundle = Mock(model=model)

            CheckpointIO().save(bundle, checkpoint_path)

            self.assertTrue(checkpoint_path.parent.is_dir())
            save_checkpoint.assert_called_once_with(
                {
                    "state_dict": {
                        "model.weight": "value",
                    },
                },
                checkpoint_path,
            )

    def test_prefix_discovery_uses_registered_provider_path(self):
        self.assertEqual(
            find_injection_state_key_prefix(
                self.create_llama_bundle()
            ),
            "model.irm.",
        )
        self.assertEqual(
            find_injection_state_key_prefix(
                self.create_gpt2_bundle(ModelVariant.IRM)
            ),
            "transformer.irm.",
        )

    def test_prefix_discovery_rejects_unregistered_module(self):
        bundle = self.create_gpt2_bundle(ModelVariant.BASE)
        bundle.injection = InjectionHandle(
            FeedForwardIRM(
                hidden_size=8,
                target_layers=[1],
                size_modifier=2,
            )
        )

        with self.assertRaisesRegex(
            ValueError,
            "Injection module must be registered beneath the model",
        ):
            find_injection_state_key_prefix(bundle)

    def test_irm_checkpoint_requires_resolved_irm_state(self):
        with self.assertRaisesRegex(
            ValueError,
            r"state key beginning with 'transformer\.irm\.'",
        ):
            validate_checkpoint_for_variant(
                {"model.weight": "value"},
                ModelVariant.IRM,
                "transformer.irm.",
            )

    def test_training_can_initialize_irm_from_base_checkpoint(self):
        validate_checkpoint_for_variant(
            {"model.weight": "value"},
            ModelVariant.IRM,
            "transformer.irm.",
            allow_base_checkpoint_for_irm=True,
        )
        validate_loaded_checkpoint_keys(
            ModelVariant.IRM,
            ["transformer.irm.network.0.weight"],
            [],
            "transformer.irm.",
            allow_base_checkpoint_for_irm=True,
        )

    def test_base_initialization_reports_non_irm_mismatches(self):
        with self.assertRaisesRegex(
            ValueError,
            (
                "missing keys: model.weight; "
                "unexpected keys: old.weight"
            ),
        ):
            validate_loaded_checkpoint_keys(
                ModelVariant.IRM,
                [
                    "transformer.irm.network.0.weight",
                    "model.weight",
                ],
                ["old.weight"],
                "transformer.irm.",
                allow_base_checkpoint_for_irm=True,
            )

    def test_gpt2_initializes_from_base_checkpoint(self):
        base_bundle = self.create_gpt2_bundle(ModelVariant.BASE)
        irm_bundle = self.create_gpt2_bundle(ModelVariant.IRM)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory) / "base.ckpt"
            )
            torch.save(
                {"state_dict": base_bundle.model.state_dict()},
                checkpoint_path,
            )

            CheckpointIO().load(
                irm_bundle,
                checkpoint_path,
                allow_base_checkpoint_for_irm=True,
            )

    def test_gpt2_irm_checkpoint_round_trip(self):
        source_bundle = self.create_gpt2_bundle(ModelVariant.IRM)
        target_bundle = self.create_gpt2_bundle(ModelVariant.IRM)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory) / "irm.ckpt"
            )
            CheckpointIO().save(source_bundle, checkpoint_path)
            CheckpointIO().load(target_bundle, checkpoint_path)

        source_state = source_bundle.model.state_dict()
        target_state = target_bundle.model.state_dict()
        self.assertEqual(set(source_state), set(target_state))
        for state_key in source_state:
            torch.testing.assert_close(
                source_state[state_key],
                target_state[state_key],
            )

    def test_zero_signal_checkpoint_loads_into_zero_signal_irm(self):
        source_bundle = self.create_gpt2_bundle(
            ModelVariant.IRM,
            signal_dimension=0,
        )
        target_bundle = self.create_gpt2_bundle(
            ModelVariant.IRM,
            signal_dimension=0,
        )

        target_bundle.model.load_state_dict(
            source_bundle.model.state_dict(),
            strict=True,
        )

        self.assertEqual(
            target_bundle.injection.module.network[0].weight.shape,
            torch.Size([16, 8]),
        )

    def test_checkpoint_rejects_mismatched_adaptive_dimension(self):
        source_bundle = self.create_gpt2_bundle(
            ModelVariant.IRM,
            signal_dimension=0,
        )
        target_bundle = self.create_gpt2_bundle(
            ModelVariant.IRM,
            signal_dimension=2,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = (
                Path(temporary_directory) / "zero-signal.ckpt"
            )
            CheckpointIO().save(source_bundle, checkpoint_path)

            with self.assertRaisesRegex(
                RuntimeError,
                (
                    "size mismatch for "
                    "transformer\\.irm\\.network\\.0\\.weight"
                ),
            ):
                CheckpointIO().load(target_bundle, checkpoint_path)

    def test_gpt2_legacy_basic_forward_keys_load(self):
        source_bundle = self.create_gpt2_bundle(ModelVariant.IRM)
        target_bundle = self.create_gpt2_bundle(ModelVariant.IRM)
        legacy_state_dictionary = {
            state_key.replace(
                "transformer.irm.network.",
                "transformer.irm.basic_forward.",
            ): value
            for state_key, value
            in source_bundle.model.state_dict().items()
        }

        with (
            tempfile.TemporaryDirectory() as temporary_directory
        ):
            checkpoint_path = (
                Path(temporary_directory) / "legacy.ckpt"
            )
            torch.save(
                {"state_dict": legacy_state_dictionary},
                checkpoint_path,
            )
            CheckpointIO().load(target_bundle, checkpoint_path)

    def test_base_checkpoint_rejects_any_exact_irm_path_segment(self):
        with self.assertRaisesRegex(
            ValueError,
            "Base checkpoint must not contain IRM state keys",
        ):
            validate_checkpoint_for_variant(
                {"transformer.irm.network.0.weight": "value"},
                ModelVariant.BASE,
                None,
            )

        validate_checkpoint_for_variant(
            {"model.confirm.weight": "value"},
            ModelVariant.BASE,
            None,
        )

    def test_irm_bundle_requires_registered_injection_handle(self):
        with self.assertRaisesRegex(
            ValueError,
            "IRM model bundle must expose an injection handle",
        ):
            validate_checkpoint_for_variant(
                {"model.weight": "value"},
                ModelVariant.IRM,
                None,
                allow_base_checkpoint_for_irm=True,
            )

    def test_irm_load_allows_legacy_layer_aliases(self):
        validate_loaded_checkpoint_keys(
            ModelVariant.IRM,
            [],
            ["model.layers.1.irm.network.0.weight"],
            "model.irm.",
        )

    def test_loaded_checkpoint_reports_invalid_keys(self):
        with self.assertRaisesRegex(
            ValueError,
            "missing keys: model.weight; unexpected keys: old.weight",
        ):
            validate_loaded_checkpoint_keys(
                ModelVariant.BASE,
                ["model.weight"],
                ["old.weight"],
                None,
            )


if __name__ == "__main__":
    unittest.main()
