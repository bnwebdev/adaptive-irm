# Task 2: Isolate Llama Model Values in a Profile Resolver

## Context

Architecture facts such as hidden size and layer count describe Llama-2, not an individual experiment. Repeating them in every experiment configuration allows the selected model name and architecture values to disagree.

This task introduces provider-owned profiles without changing model construction.

## Prerequisites

- Tasks 0 and 1 are complete and approved.
- Read `docs/configuration.md` and `docs/model_architecture.md`.

## Detailed Description

Create a Llama profile file containing the existing 7B and 13B values:

```yaml
llama2_7b_chat:
  model_id: meta-llama/Llama-2-7b-chat-hf
  tokenizer_id: meta-llama/Llama-2-7b-chat-hf
  architecture_overrides:
    hidden_size: 4096
    intermediate_size: 11008
    num_hidden_layers: 32
    num_attention_heads: 32
    num_key_value_heads: 32
    max_position_embeddings: 128
    vocab_size: 32000

llama2_13b_chat:
  model_id: meta-llama/Llama-2-13b-chat-hf
  tokenizer_id: meta-llama/Llama-2-13b-chat-hf
  architecture_overrides:
    hidden_size: 5120
    intermediate_size: 13824
    num_hidden_layers: 40
    num_attention_heads: 40
    num_key_value_heads: 40
    max_position_embeddings: 128
    vocab_size: 32000
```

Create `ResolvedModelProfile` in its own file:

```python
@dataclass(frozen=True)
class ResolvedModelProfile:
    provider: str
    name: str
    model_id: str
    tokenizer_id: str
    architecture_overrides: dict[str, Any]

    @property
    def hidden_size(self) -> int:
        return int(self.architecture_overrides["hidden_size"])

    @property
    def number_of_hidden_layers(self) -> int:
        return int(
            self.architecture_overrides["num_hidden_layers"]
        )

    @property
    def maximum_sequence_length(self) -> int:
        return int(
            self.architecture_overrides[
                "max_position_embeddings"
            ]
        )
```

Because the one-class-per-file rule prohibits placing the resolver in the same file, create `LlamaProfileResolver` separately:

```python
class LlamaProfileResolver:
    def __init__(self, profile_path: Path):
        self.profile_path = profile_path

    def resolve(self, profile_name: str) -> ResolvedModelProfile:
        profiles = load_yaml_mapping(self.profile_path)
        raw_profile = profiles.get(profile_name)

        if raw_profile is None:
            available_profiles = ", ".join(sorted(profiles))
            raise UnknownModelProfileError(
                f"Unknown Llama profile '{profile_name}'. "
                f"Available profiles: {available_profiles}"
            )

        return ResolvedModelProfile(
            provider="llama",
            name=profile_name,
            model_id=raw_profile["model_id"],
            tokenizer_id=raw_profile["tokenizer_id"],
            architecture_overrides=raw_profile[
                "architecture_overrides"
            ],
        )
```

Use a shared YAML-loading utility rather than duplicating YAML reading from Task 1.

Do not place these experiment choices in a provider profile:

- dataset paths;
- IRM source or target layers;
- learning rate or epochs;
- runtime devices;
- output paths;
- credentials.

Do not change `get_HF_config()` or current model creation yet. It will become removable only after runtime migration.

## Validation

- Resolve both profiles and compare their values with current `get_HF_config()`.
- Verify the 7B profile has 32 layers and the 13B profile has 40 layers.
- Verify unknown-profile errors list available names.
- Update `docs/configuration.md` and `docs/model_architecture.md` to describe the additive profile resolver.

## Acceptance Criteria

- Architecture facts are available through `ResolvedModelProfile`.
- The experiment YAML selects only `provider` and `profile`.
- Provider profiles contain no experiment or secret values.
- Existing model construction remains unchanged.
