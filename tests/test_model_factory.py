import unittest
from pathlib import Path
from unittest.mock import Mock

from configuration import IRMSpec
from configuration import ModelSpec
from model_factory import DuplicateProviderError
from model_factory import ModelFactory
from model_factory import ModelProvider
from model_factory import ModelRegistry
from model_factory import ModelVariant
from model_factory import UnknownProviderError
from model_profiles import ResolvedModelProfile


class ModelFactoryTest(unittest.TestCase):
    def setUp(self):
        self.profile = ResolvedModelProfile(
            provider="fake",
            name="small",
            model_id="fake/model",
            tokenizer_id="fake/tokenizer",
            architecture_overrides={
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "max_position_embeddings": 32,
            },
        )
        self.tokenizer = Mock(name="tokenizer")
        self.model = Mock(name="model")
        self.provider = Mock(spec=ModelProvider)
        self.provider.resolve_profile.return_value = self.profile
        self.provider.create_tokenizer.return_value = self.tokenizer
        self.provider.create_base_model.return_value = self.model
        self.registry = ModelRegistry()
        self.registry.register("fake", self.provider)
        self.factory = ModelFactory(self.registry)
        self.model_spec = ModelSpec(
            provider="fake",
            profile="small",
            weights_path=Path("weights/base.ckpt"),
        )

    def test_registry_rejects_duplicate_provider(self):
        with self.assertRaisesRegex(DuplicateProviderError, "^fake$"):
            self.registry.register(
                "fake",
                Mock(spec=ModelProvider),
            )

    def test_registry_unknown_provider_lists_sorted_available_names(self):
        second_provider = Mock(spec=ModelProvider)
        self.registry.register("another", second_provider)

        with self.assertRaises(UnknownProviderError) as raised_error:
            self.registry.get("missing")

        self.assertEqual(
            str(raised_error.exception),
            "Unknown provider 'missing'. "
            "Available providers: another, fake",
        )

    def test_create_tokenizer_does_not_create_model(self):
        tokenizer = self.factory.create_tokenizer(self.model_spec)

        self.assertIs(tokenizer, self.tokenizer)
        self.provider.resolve_profile.assert_called_once_with("small")
        self.provider.create_tokenizer.assert_called_once_with(self.profile)
        self.provider.create_base_model.assert_not_called()

    def test_create_base_bundle_uses_provider_products(self):
        bundle = self.factory.create_bundle(
            self.model_spec,
            ModelVariant.BASE,
        )

        self.assertIs(bundle.model, self.model)
        self.assertIs(bundle.tokenizer, self.tokenizer)
        self.assertIs(bundle.profile, self.profile)
        self.assertEqual(bundle.variant, ModelVariant.BASE)
        self.assertEqual(bundle.maximum_sequence_length, 32)
        self.assertIsNone(bundle.injection)

    def test_bundle_honors_smaller_maximum_sequence_length(self):
        model_spec = ModelSpec(
            provider="fake",
            profile="small",
            maximum_sequence_length=16,
        )

        bundle = self.factory.create_bundle(
            model_spec,
            ModelVariant.BASE,
        )

        self.assertEqual(bundle.maximum_sequence_length, 16)

    def test_excessive_maximum_sequence_length_is_rejected_before_construction(
        self,
    ):
        model_spec = ModelSpec(
            provider="fake",
            profile="small",
            maximum_sequence_length=33,
        )

        with self.assertRaisesRegex(
            ValueError,
            "Requested maximum sequence length 33 for profile 'small' "
            "exceeds profile limit 32",
        ):
            self.factory.create_tokenizer(model_spec)

        self.provider.create_tokenizer.assert_not_called()
        self.provider.create_base_model.assert_not_called()

    def test_create_irm_bundle_uses_provider_attachment(self):
        irm_spec = IRMSpec(source_layer=0, target_layers=(1,))
        injection = Mock(name="injection")
        self.provider.attach_irm.return_value = injection

        bundle = self.factory.create_bundle(
            self.model_spec,
            ModelVariant.IRM,
            irm_spec,
        )

        self.provider.attach_irm.assert_called_once_with(
            self.model,
            self.profile,
            irm_spec,
        )
        self.assertIs(bundle.model, self.model)
        self.assertIs(bundle.tokenizer, self.tokenizer)
        self.assertIs(bundle.profile, self.profile)
        self.assertEqual(bundle.variant, ModelVariant.IRM)
        self.assertEqual(bundle.maximum_sequence_length, 32)
        self.assertIs(bundle.injection, injection)

    def test_create_irm_bundle_requires_specification(self):
        with self.assertRaisesRegex(
            ValueError,
            "^IRM bundle construction requires an IRM specification$",
        ):
            self.factory.create_bundle(
                self.model_spec,
                ModelVariant.IRM,
            )

        self.provider.resolve_profile.assert_not_called()
        self.provider.create_tokenizer.assert_not_called()
        self.provider.create_base_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
