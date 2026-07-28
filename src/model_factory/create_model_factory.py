from model_factory.gpt2_provider import GPT2Provider
from model_factory.llama_provider import LlamaProvider
from model_factory.model_factory import ModelFactory
from model_factory.model_factory_constants import (
    DEFAULT_GPT2_PROFILE_PATH,
    DEFAULT_LLAMA_PROFILE_PATH,
)
from model_factory.model_registry import ModelRegistry
from model_profiles import GPT2ProfileResolver
from model_profiles import LlamaProfileResolver
from model_profiles.model_profile_constants import GPT2_PROVIDER
from model_profiles.model_profile_constants import LLAMA_PROVIDER


def create_model_factory() -> ModelFactory:
    registry = ModelRegistry()
    registry.register(
        GPT2_PROVIDER,
        GPT2Provider(
            GPT2ProfileResolver(DEFAULT_GPT2_PROFILE_PATH)
        ),
    )
    registry.register(
        LLAMA_PROVIDER,
        LlamaProvider(
            LlamaProfileResolver(DEFAULT_LLAMA_PROFILE_PATH)
        ),
    )
    return ModelFactory(registry)
