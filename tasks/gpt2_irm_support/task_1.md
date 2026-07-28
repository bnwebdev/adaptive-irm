# Task 1: Add GPT-2 Profile and Base Provider

## Context

The factory/provider boundary is intended to isolate model-family-specific
identity, tokenizer construction, architecture facts, and model construction.
This task adds GPT-2 base construction without IRM hooks.

## Prerequisites

- Task 0 is complete and approved.
- Read `docs/model_architecture.md`, `docs/configuration.md`, and
  `docs/project_overview.md`.
- Use the existing `ModelProvider` and `ResolvedModelProfile` contracts.

## Scope Boundaries

- Support only `openai-community/gpt2` as profile `gpt2_base`.
- Do not add medium, large, XL, fine-tuned, chat, or cross-attention variants.
- Do not download model artifacts in automated tests.
- Do not implement IRM attachment or checkpoint changes in this task.

## Detailed Description

Add a provider constant and a dedicated profile file:

```yaml
gpt2_base:
  model_id: openai-community/gpt2
  tokenizer_id: openai-community/gpt2
  architecture_overrides:
    hidden_size: 768
    num_hidden_layers: 12
    num_attention_heads: 12
    max_position_embeddings: 1024
    vocab_size: 50257
```

The values must remain compatible with the pretrained checkpoint. Do not set a
smaller positional-embedding value from the experiment override.

Add `GPT2ProfileResolver` in its own file, mirroring the validated Llama resolver
behavior while producing provider-specific error text:

```python
class GPT2ProfileResolver:
    def resolve(self, profile_name):
        profiles = load_yaml_mapping(self.profile_path)
        raw_profile = profiles.get(profile_name)
        if raw_profile is None:
            raise UnknownModelProfileError(...)
        return ResolvedModelProfile(...)
```

Add `GPT2Provider` in its own file:

```python
class GPT2Provider(ModelProvider):
    def resolve_profile(self, profile_name):
        return self.profile_resolver.resolve(profile_name)

    def create_tokenizer(self, profile):
        tokenizer = AutoTokenizer.from_pretrained(
            profile.tokenizer_id,
            token=read_hugging_face_token(),
            use_fast=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def create_base_model(self, profile):
        configuration = AutoConfig.from_pretrained(...)
        for name, value in profile.architecture_overrides.items():
            setattr(configuration, name, value)
        return AutoModelForCausalLM.from_pretrained(
            profile.model_id,
            config=configuration,
            token=...,
        )
```

Keep reusable constants in constant files, export the new provider/resolver from
their package entrypoints, and register `gpt2` in `create_model_factory()` using a
dedicated default profile path.

Until Task 2, `attach_irm()` may fail with a clear
`NotImplementedError("GPT-2 IRM attachment is not implemented")`; base bundle and
tokenizer construction must be complete.

## Expected Error Behavior

- Unknown GPT-2 profiles raise `UnknownModelProfileError` and list available
  profile names.
- A tokenizer without EOS cannot be made valid by assigning padding; raise a
  clear value error rather than leaving `pad_token_id` undefined.
- Hugging Face configuration/model errors propagate with their original context.
- Existing unknown-provider and duplicate-provider behavior remains unchanged.

## Validation

- Add resolver tests for all GPT-2 profile fields and unknown-profile messages.
- Add provider tests for resolver delegation, optional Hugging Face token use,
  EOS padding assignment, existing padding preservation, architecture overrides,
  and default registry registration.
- Add a factory base-bundle test for `ModelSpec(provider="gpt2",
  profile="gpt2_base")` using mocked Hub constructors.
- Run focused GPT-2 tests and:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

- Update architecture, configuration, and project-overview documentation.
- Inspect the unstaged diff and confirm it contains only this task.

## Acceptance Criteria

- `create_model_factory()` resolves the `gpt2` provider.
- Tokenizer-only construction does not instantiate a model.
- Base GPT-2 construction is reachable through the same public factory API as
  Llama.
- The profile reports a 768 hidden size, 12 layers, and 1024 maximum positions.
- No GPT-2 internal layer paths leak into generic factory or workflow code.
- Required documentation and the complete test suite are current and passing.
