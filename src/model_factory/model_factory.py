from transformers import PreTrainedTokenizerBase

from configuration import IRMSpec
from configuration import ModelSpec
from model_factory.model_bundle import ModelBundle
from model_factory.model_registry import ModelRegistry
from model_factory.model_variant import ModelVariant


class ModelFactory:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def create_tokenizer(
        self,
        model_spec: ModelSpec,
    ) -> PreTrainedTokenizerBase:
        provider = self.registry.get(model_spec.provider)
        profile = provider.resolve_profile(model_spec.profile)
        return provider.create_tokenizer(profile)

    def create_bundle(
        self,
        model_spec: ModelSpec,
        variant: ModelVariant,
        irm_spec: IRMSpec | None = None,
    ) -> ModelBundle:
        provider = self.registry.get(model_spec.provider)
        profile = provider.resolve_profile(model_spec.profile)
        tokenizer = provider.create_tokenizer(profile)
        model = provider.create_base_model(profile)

        if variant == ModelVariant.IRM:
            raise NotImplementedError(
                "IRM bundle construction is not available yet"
            )

        return ModelBundle(
            model=model,
            tokenizer=tokenizer,
            profile=profile,
            variant=ModelVariant.BASE,
        )
