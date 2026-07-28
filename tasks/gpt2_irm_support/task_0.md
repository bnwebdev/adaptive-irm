# Task 0: Add the Effective Sequence-Length Contract

## Context

GPT-2 has learned positional embeddings for 1024 positions. Reducing the Hugging
Face configuration's positional-embedding size before loading pretrained weights
would create incompatible tensor shapes. Experiments still need a way to request
a smaller operational sequence length for memory control.

This task adds a model-wide effective limit without adding GPT-2 itself.

## Prerequisites

- The GPT-2 IRM support plan is approved.
- Read `docs/configuration.md`, `docs/training_pipeline.md`, and
  `docs/inference_pipeline.md`.
- Do not change provider-specific construction or checkpoint behavior.

## Scope Boundaries

- Add one optional field under the existing `model` configuration section.
- Use the effective limit in training and inference.
- Do not resize positional embeddings, truncate prompts silently, or add separate
  data/inference sequence settings.
- Preserve the current Llama default of 128.

## Detailed Description

Add `MAXIMUM_SEQUENCE_LENGTH` to the shared configuration constants and extend
`ModelSpec`:

```python
@dataclass(frozen=True)
class ModelSpec:
    provider: str
    profile: str
    weights_path: Path | None = None
    maximum_sequence_length: int | None = None
```

Parsing accepts either null/omitted or a positive non-boolean integer. Invalid
values raise `ConfigurationError`.

Extend `ModelBundle` with a required effective `maximum_sequence_length`. Resolve
it in `ModelFactory` for both tokenizer-only and bundle construction:

```python
profile = provider.resolve_profile(model_spec.profile)
profile_limit = profile.maximum_sequence_length
requested_limit = model_spec.maximum_sequence_length

if requested_limit is None:
    effective_limit = profile_limit
elif requested_limit > profile_limit:
    raise ValueError(...)
else:
    effective_limit = requested_limit
```

Keep the resolution logic focused and shared by factory paths so invalid
provider/profile combinations do not behave differently between data
preparation and model construction.

Training passes `model_bundle.maximum_sequence_length` to `DataModule` instead
of reading the limit directly from the profile.

Inference tokenizes each prompt first and validates:

```python
prompt_token_count = tokenized_prompt["input_ids"].shape[-1]
requested_total = (
    prompt_token_count + inference_spec.max_new_tokens
)
if requested_total > model_bundle.maximum_sequence_length:
    raise ValueError(...)
```

Perform this check before calling `model.generate()`. Comparison mode inherits
the same validation for both bundles.

## Expected Error Behavior

- Reject zero, negative, boolean, string, and non-integer
  `model.maximum_sequence_length` values during configuration loading.
- Reject an override above the resolved profile limit before model construction.
  The error must include the requested value, profile name, and profile limit.
- Reject inference whose prompt tokens plus `max_new_tokens` exceed the effective
  limit. The error must include all three counts.
- Do not silently clamp or truncate any value.

## Validation

- Extend configuration tests for omitted, null, valid, and invalid values.
- Extend factory tests for profile default, smaller override, and excessive
  override.
- Update training orchestration tests to assert the effective bundle value reaches
  `DataModule`.
- Extend inference tests for exact-boundary success and one-token overflow.
- Run:

```bash
PYTHONPATH=src python -m unittest \
  tests.test_experiment_configuration \
  tests.test_model_factory \
  tests.test_training_migration \
  tests.test_inference_runner

PYTHONPATH=src python -m unittest discover -s tests
```

- Update configuration, training, and inference documentation.
- Inspect the unstaged diff and confirm it contains only this task.

## Acceptance Criteria

- Existing configurations remain valid without the new field.
- Llama continues to default to its profile's 128-token limit.
- The override affects training and inference but never Hugging Face architecture
  overrides.
- Every created bundle carries an explicit effective limit.
- Required documentation and the complete test suite are current and passing.
