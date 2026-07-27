import os
import unittest
from unittest.mock import Mock
from unittest.mock import patch

from model_factory import create_default_model_factory
from model_factory import LlamaProvider
from model_profiles import ResolvedModelProfile


class LlamaProviderTest(unittest.TestCase):
    def setUp(self):
        self.profile_resolver = Mock()
        self.provider = LlamaProvider(self.profile_resolver)
        self.profile = ResolvedModelProfile(
            provider="llama",
            name="test",
            model_id="model-id",
            tokenizer_id="tokenizer-id",
            architecture_overrides={
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "max_position_embeddings": 64,
            },
        )

    def test_resolve_profile_delegates_to_llama_resolver(self):
        self.profile_resolver.resolve.return_value = self.profile

        profile = self.provider.resolve_profile("test")

        self.assertIs(profile, self.profile)
        self.profile_resolver.resolve.assert_called_once_with("test")

    def test_default_factory_registers_llama_provider(self):
        factory = create_default_model_factory()

        provider = factory.registry.get("llama")

        self.assertIsInstance(provider, LlamaProvider)

    @patch("model_factory.llama_provider.AutoTokenizer")
    def test_tokenizer_uses_profile_identifier_and_sets_missing_padding(
        self,
        auto_tokenizer,
    ):
        tokenizer = Mock()
        tokenizer.pad_token = None
        tokenizer.eos_token = "</s>"
        auto_tokenizer.from_pretrained.return_value = tokenizer

        with patch.dict(os.environ, {"HF_TOKEN": "test-token"}):
            result = self.provider.create_tokenizer(self.profile)

        self.assertIs(result, tokenizer)
        self.assertEqual(tokenizer.pad_token, "</s>")
        auto_tokenizer.from_pretrained.assert_called_once_with(
            "tokenizer-id",
            token="test-token",
            use_fast=False,
        )

    @patch("model_factory.llama_provider.AutoTokenizer")
    def test_tokenizer_preserves_existing_padding(self, auto_tokenizer):
        tokenizer = Mock()
        tokenizer.pad_token = "<pad>"
        tokenizer.eos_token = "</s>"
        auto_tokenizer.from_pretrained.return_value = tokenizer

        with patch.dict(os.environ, {}, clear=True):
            result = self.provider.create_tokenizer(self.profile)

        self.assertIs(result, tokenizer)
        self.assertEqual(tokenizer.pad_token, "<pad>")
        auto_tokenizer.from_pretrained.assert_called_once_with(
            "tokenizer-id",
            token=None,
            use_fast=False,
        )

    @patch("model_factory.llama_provider.AutoModelForCausalLM")
    @patch("model_factory.llama_provider.AutoConfig")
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
        self.assertEqual(hugging_face_configuration.hidden_size, 32)
        self.assertEqual(hugging_face_configuration.num_hidden_layers, 4)
        self.assertEqual(
            hugging_face_configuration.max_position_embeddings,
            64,
        )
        auto_model.from_pretrained.assert_called_once_with(
            "model-id",
            config=hugging_face_configuration,
            token="test-token",
        )

    def test_irm_attachment_reports_temporary_error(self):
        with self.assertRaisesRegex(
            NotImplementedError,
            "Llama IRM attachment is not available yet",
        ):
            self.provider.attach_irm(
                Mock(),
                self.profile,
                Mock(),
            )


if __name__ == "__main__":
    unittest.main()
