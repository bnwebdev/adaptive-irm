# Task 3: Add Provider Registry and Model Factory

## Context

Introduce the abstract factory boundary without switching current runtime behavior. The factory selects a model-family provider and asks it to create the related tokenizer and model products.

Downstream code will later receive a `ModelBundle` instead of importing concrete model classes.

## Prerequisites

- Tasks 0–2 are complete and approved.
- Read the current architecture and new profile sections in `docs/`.

## Detailed Description

Create each of these in a separate file:

- `ModelVariant`;
- `ModelBundle`;
- `ModelProvider`;
- `ModelRegistry`;
- `ModelFactory`;
- `LlamaProvider`.

The types must have these responsibilities:

```python
class ModelVariant(str, Enum):
    BASE = "base"
    IRM = "irm"
```

```python
@dataclass
class ModelBundle:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    profile: ResolvedModelProfile
    variant: ModelVariant
    injection: InjectionHandle | None = None
```

Use a forward reference for `InjectionHandle` until Task 5 implements it.

```python
class ModelProvider(ABC):
    @abstractmethod
    def resolve_profile(
        self,
        profile_name: str,
    ) -> ResolvedModelProfile:
        ...

    @abstractmethod
    def create_tokenizer(
        self,
        profile: ResolvedModelProfile,
    ) -> PreTrainedTokenizerBase:
        ...

    @abstractmethod
    def create_base_model(
        self,
        profile: ResolvedModelProfile,
    ) -> PreTrainedModel:
        ...

    @abstractmethod
    def attach_irm(
        self,
        model: PreTrainedModel,
        profile: ResolvedModelProfile,
        irm_spec: IRMSpec,
    ) -> "InjectionHandle":
        ...
```

The registry must reject duplicate and unknown names:

```python
class ModelRegistry:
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
            available = ", ".join(sorted(self.providers))
            raise UnknownProviderError(
                f"Unknown provider '{provider_name}'. "
                f"Available providers: {available}"
            )

        return self.providers[provider_name]
```

`LlamaProvider` must:

- resolve profiles through `LlamaProfileResolver`;
- create tokenizers through `AutoTokenizer`;
- set the EOS token as padding only if no padding token exists;
- create models through `AutoConfig` and `AutoModelForCausalLM`;
- apply profile architecture overrides before model construction;
- read authentication through a dedicated credential utility;
- raise a clear `NotImplementedError` for IRM attachment until Task 6.

```python
def create_base_model(self, profile):
    hugging_face_configuration = AutoConfig.from_pretrained(
        profile.model_id,
        token=read_hugging_face_token(),
    )

    for attribute_name, attribute_value in (
        profile.architecture_overrides.items()
    ):
        setattr(
            hugging_face_configuration,
            attribute_name,
            attribute_value,
        )

    return AutoModelForCausalLM.from_pretrained(
        profile.model_id,
        config=hugging_face_configuration,
        token=read_hugging_face_token(),
    )
```

The factory owns public construction:

```python
class ModelFactory:
    def create_tokenizer(self, model_spec: ModelSpec):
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
```

Add a composition utility that creates the default registry and factory. Entry scripts must eventually use this shared composition function rather than registering providers themselves.

Do not modify production entrypoints in this task.

## Validation

- Use a fake provider to validate registry and factory behavior without downloading weights.
- Verify `create_tokenizer()` does not create a model.
- Verify unknown and duplicate provider errors.
- Verify IRM bundle requests produce the intentional temporary error.
- Update `docs/model_architecture.md` with the additive factory boundary.

## Acceptance Criteria

- The provider, registry, factory, bundle, and enum obey one-class-per-file.
- No training/data/runtime configuration enters the factory.
- Llama-specific construction exists only in `LlamaProvider`.
- Current production execution remains unchanged.
