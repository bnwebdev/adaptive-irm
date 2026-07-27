# Task 4: Migrate Tokenizer and Base Model Creation

## Context

Begin using `ModelFactory` for workflows that do not require IRM. This is the first runtime migration and intentionally leaves IRM inference and training on the legacy path.

The factory must create both the tokenizer and base model. Callers must not invoke a provider directly.

## Prerequisites

- Tasks 0–3 are complete and approved.
- Read the setup and base-inference flows in `docs/`.

## Detailed Description

Reuse the credential utility introduced with the factory boundary:

```python
def read_hugging_face_token() -> str | None:
    return os.getenv("HF_TOKEN")
```

Passing `None` must allow Hugging Face to use its saved login state. Do not add fallback tokens, placeholders that resemble credentials, or token fields in YAML.

Update `setup.py` to load the new configuration and use the shared factory composition:

```python
def main() -> None:
    arguments = parse_setup_arguments()
    configuration = load_experiment_config(
        arguments.configuration_path
    )
    model_factory = create_default_model_factory()

    base_bundle = model_factory.create_bundle(
        model_spec=configuration.model,
        variant=ModelVariant.BASE,
    )

    checkpoint_path = require_base_checkpoint_path(
        configuration.model
    )
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {"state_dict": base_bundle.model.state_dict()},
        checkpoint_path,
    )
```

Argument parsing and `require_base_checkpoint_path()` must be separate utilities.

For the `hf_load` base inference branch, replace direct Llama construction:

```python
base_bundle = model_factory.create_bundle(
    model_spec=configuration.model,
    variant=ModelVariant.BASE,
)

model = base_bundle.model
tokenizer = base_bundle.tokenizer
```

For the `static_load` branch, create the base bundle first and then load the current checkpoint shape:

```python
checkpoint = torch.load(
    configuration.model.weights_path,
    map_location="cpu",
)
state_dictionary = checkpoint.get("state_dict", checkpoint)

missing_keys, unexpected_keys = (
    base_bundle.model.load_state_dict(
        state_dictionary,
        strict=False,
    )
)
```

Validate missing and unexpected keys. A base checkpoint must not silently ignore missing base-model weights. Put checkpoint-key validation in a dedicated utility.

Remove concrete `LlamaTokenizer` and copied base-Llama imports from `setup.py` and migrated base-inference code.

Do not migrate:

- `irm_load`;
- `irm_deactivated`;
- training;
- data preparation.

## Validation

- Verify setup saves `{"state_dict": ...}`.
- Verify the factory chooses the profile’s model and tokenizer identifiers.
- Verify base inference uses the bundle’s tokenizer.
- Compare representative prompt token IDs and special-token IDs between the legacy
  `LlamaTokenizer` path and the factory tokenizer. The factory must use the slow
  tokenizer implementation and produce the same IDs for the checked-in Llama
  profiles.
- Verify the resolved architecture overrides match the legacy `model_config` values
  and that current base checkpoint keys load without silently losing base-model
  weights.
- Verify no credential is read from source or YAML.
- Update setup, inference, and checkpoint documentation to reflect the partially migrated state.

## Acceptance Criteria

- `setup.py` constructs no concrete Llama/tokenizer class.
- Base inference uses `ModelFactory`.
- IRM inference and training remain unchanged.
- Existing checkpoint shape is retained.
- Checked-in Llama profiles retain legacy tokenizer, special-token, architecture,
  and checkpoint behavior.
- Tokenizer creation still happens inside `ModelFactory`.
