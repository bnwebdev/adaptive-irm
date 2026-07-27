from model_factory.duplicate_provider_error import DuplicateProviderError
from model_factory.model_provider import ModelProvider
from model_factory.unknown_provider_error import UnknownProviderError


class ModelRegistry:
    def __init__(self) -> None:
        self.providers: dict[str, ModelProvider] = {}

    def register(
        self,
        provider_name: str,
        provider: ModelProvider,
    ) -> None:
        if provider_name in self.providers:
            raise DuplicateProviderError(provider_name)

        self.providers[provider_name] = provider

    def get(self, provider_name: str) -> ModelProvider:
        if provider_name not in self.providers:
            available_providers = ", ".join(sorted(self.providers))
            raise UnknownProviderError(
                f"Unknown provider '{provider_name}'. "
                f"Available providers: {available_providers}"
            )

        return self.providers[provider_name]
