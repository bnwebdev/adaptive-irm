import os
import unittest
from unittest.mock import Mock
from unittest.mock import patch

from configuration import ModelSpec
from model_factory import create_model_factory
from model_factory import GPT2Provider
from model_factory import ModelVariant
from model_profiles import ResolvedModelProfile


class GPT2ProviderTest(unittest.TestCase):
    def setUp(self):
        self.profile_resolver = Mock()
        self.provider = GPT2Provider(self.profile_resolver)
        self.profile = ResolvedModelProfile(
            provider="gpt2",
            name="test",
            model_id="model-id",
            tokenizer_id="tokenizer-id",
            architecture_overrides={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "max_position_embeddings": 64,
                "vocab_size": 128,
            },
        )

    def test_resolve_profile_delegates_to_gpt2_resolver(self):
        self.profile_resolver.resolve.return_value = self.profile

        profile = self.provider.resolve_profile("test")

        self.assertIs(profile, self.profile)
        self.profile_resolver.resolve.assert_called_once_with("test")

    def test_default_factory_registers_gpt2_provider(self):
        factory = create_model_factory()

        provider = factory.registry.get("gpt2")

        self.assertIsInstance(provider, GPT2Provider)

    @patch("model_factory.gpt2_provider.AutoTokenizer")
    def test_tokenizer_uses_profile_identifier_and_sets_missing_padding(
        self,
        auto_tokenizer,
    ):
        tokenizer = Mock()
        tokenizer.pad_token = None
        tokenizer.eos_token = "<|endoftext|>"
        tokenizer.eos_token_id = 50256
        auto_tokenizer.from_pretrained.return_value = tokenizer

        with patch.dict(os.environ, {"HF_TOKEN": "test-token"}):
            result = self.provider.create_tokenizer(self.profile)

        self.assertIs(result, tokenizer)
        self.assertEqual(tokenizer.pad_token, "<|endoftext|>")
        auto_tokenizer.from_pretrained.assert_called_once_with(
            "tokenizer-id",
            token="test-token",
            use_fast=True,
        )

    @patch("model_factory.gpt2_provider.AutoTokenizer")
    def test_tokenizer_preserves_existing_padding(self, auto_tokenizer):
        tokenizer = Mock()
        tokenizer.pad_token = "<pad>"
        tokenizer.eos_token = "<|endoftext|>"
        tokenizer.eos_token_id = 50256
        auto_tokenizer.from_pretrained.return_value = tokenizer

        with patch.dict(os.environ, {}, clear=True):
            result = self.provider.create_tokenizer(self.profile)

        self.assertIs(result, tokenizer)
        self.assertEqual(tokenizer.pad_token, "<pad>")
        auto_tokenizer.from_pretrained.assert_called_once_with(
            "tokenizer-id",
            token=None,
            use_fast=True,
        )

    @patch("model_factory.gpt2_provider.AutoTokenizer")
    def test_tokenizer_without_padding_or_eos_is_rejected(
        self,
        auto_tokenizer,
    ):
        tokenizer = Mock()
        tokenizer.pad_token = None
        tokenizer.eos_token = None
        tokenizer.eos_token_id = None
        auto_tokenizer.from_pretrained.return_value = tokenizer

        with self.assertRaisesRegex(
            ValueError,
            "^GPT-2 tokenizer has neither a padding token "
            "nor a usable EOS token$",
        ):
            self.provider.create_tokenizer(self.profile)

    @patch("model_factory.gpt2_provider.AutoTokenizer")
    def test_tokenizer_without_eos_identifier_is_rejected(
        self,
        auto_tokenizer,
    ):
        tokenizer = Mock()
        tokenizer.pad_token = None
        tokenizer.eos_token = "<|endoftext|>"
        tokenizer.eos_token_id = None
        auto_tokenizer.from_pretrained.return_value = tokenizer

        with self.assertRaisesRegex(
            ValueError,
            "^GPT-2 tokenizer has neither a padding token "
            "nor a usable EOS token$",
        ):
            self.provider.create_tokenizer(self.profile)

    @patch("model_factory.gpt2_provider.AutoModelForCausalLM")
    @patch("model_factory.gpt2_provider.AutoConfig")
    def test_base_model_applies_architecture_overrides(
        self,
        auto_configuration,
        auto_model,
    ):
        hugging_face_configuration = Mock()
        auto_configuration.from_pretrained.return_value = (
            hugging_face_configuration
        )
        model = Mock()
        auto_model.from_pretrained.return_value = model

        with patch.dict(os.environ, {"HF_TOKEN": "test-token"}):
            result = self.provider.create_base_model(self.profile)

        self.assertIs(result, model)
        auto_configuration.from_pretrained.assert_called_once_with(
            "model-id",
            token="test-token",
        )
        for attribute_name, attribute_value in (
            self.profile.architecture_overrides.items()
        ):
            self.assertEqual(
                getattr(hugging_face_configuration, attribute_name),
                attribute_value,
            )
        auto_model.from_pretrained.assert_called_once_with(
            "model-id",
            config=hugging_face_configuration,
            token="test-token",
        )

    @patch("model_factory.gpt2_provider.AutoModelForCausalLM")
    @patch("model_factory.gpt2_provider.AutoConfig")
    @patch("model_factory.gpt2_provider.AutoTokenizer")
    def test_default_factory_tokenizer_does_not_create_model(
        self,
        auto_tokenizer,
        auto_configuration,
        auto_model,
    ):
        tokenizer = Mock()
        tokenizer.pad_token = "<pad>"
        auto_tokenizer.from_pretrained.return_value = tokenizer

        result = create_model_factory().create_tokenizer(
            ModelSpec(provider="gpt2", profile="gpt2_base")
        )

        self.assertIs(result, tokenizer)
        auto_configuration.from_pretrained.assert_not_called()
        auto_model.from_pretrained.assert_not_called()

    @patch("model_factory.gpt2_provider.AutoModelForCausalLM")
    @patch("model_factory.gpt2_provider.AutoConfig")
    @patch("model_factory.gpt2_provider.AutoTokenizer")
    def test_default_factory_creates_gpt2_base_bundle(
        self,
        auto_tokenizer,
        auto_configuration,
        auto_model,
    ):
        tokenizer = Mock()
        tokenizer.pad_token = None
        tokenizer.eos_token = "<|endoftext|>"
        tokenizer.eos_token_id = 50256
        auto_tokenizer.from_pretrained.return_value = tokenizer
        hugging_face_configuration = Mock()
        auto_configuration.from_pretrained.return_value = (
            hugging_face_configuration
        )
        model = Mock()
        auto_model.from_pretrained.return_value = model

        bundle = create_model_factory().create_bundle(
            ModelSpec(provider="gpt2", profile="gpt2_base"),
            ModelVariant.BASE,
        )

        self.assertIs(bundle.model, model)
        self.assertIs(bundle.tokenizer, tokenizer)
        self.assertEqual(bundle.profile.provider, "gpt2")
        self.assertEqual(bundle.profile.name, "gpt2_base")
        self.assertEqual(bundle.maximum_sequence_length, 1024)
        self.assertEqual(bundle.variant, ModelVariant.BASE)
        self.assertIsNone(bundle.injection)


if __name__ == "__main__":
    unittest.main()
