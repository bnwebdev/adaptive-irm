from transformers import PreTrainedTokenizerBase

from configuration import IRMSpec
from configuration import ModelSpec
from model_factory.model_bundle import ModelBundle
from model_factory.model_registry import ModelRegistry
from model_factory.model_variant import ModelVariant
from model_factory.resolve_maximum_sequence_length import (
    resolve_maximum_sequence_length,
)


class ModelFactory:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def create_tokenizer(
        self,
        model_spec: ModelSpec,
    ) -> PreTrainedTokenizerBase:
        provider = self.registry.get(model_spec.provider)
        profile = provider.resolve_profile(model_spec.profile)
        resolve_maximum_sequence_length(model_spec, profile)
        return provider.create_tokenizer(profile)

    def create_bundle(
        self,
        model_spec: ModelSpec,
        variant: ModelVariant,
        irm_spec: IRMSpec | None = None,
    ) -> ModelBundle:
        if (
            variant == ModelVariant.IRM
            and irm_spec is None
        ):
            raise ValueError(
                "IRM bundle construction requires an IRM specification"
            )

        provider = self.registry.get(model_spec.provider)
        profile = provider.resolve_profile(model_spec.profile)
        maximum_sequence_length = resolve_maximum_sequence_length(
            model_spec,
            profile,
        )
        tokenizer = provider.create_tokenizer(profile)
        model = provider.create_base_model(profile)

        if variant == ModelVariant.IRM:
            injection = provider.attach_irm(
                model,
                profile,
                irm_spec,
            )
            return ModelBundle(
                model=model,
                tokenizer=tokenizer,
                profile=profile,
                variant=ModelVariant.IRM,
                maximum_sequence_length=maximum_sequence_length,
                injection=injection,
            )

        return ModelBundle(
            model=model,
            tokenizer=tokenizer,
            profile=profile,
            variant=ModelVariant.BASE,
            maximum_sequence_length=maximum_sequence_length,
        )
