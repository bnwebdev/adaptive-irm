# Task 12: Explain Model Providers and Migration Workflow

## Context

Finalize developer documentation after legacy removal. A developer unfamiliar with the repository must be able to run the project and understand how a future provider would be added without reading migration history.

This task changes documentation only.

## Prerequisites

- Tasks 0–11 are complete and approved.
- All documentation already reflects the completed implementation state.

## Detailed Description

Update the main README with this workflow:

```text
1. Install dependencies.
2. Authenticate with Hugging Face or set HF_TOKEN.
3. Create a minimal experiment YAML.
4. Prepare data.
5. Train an IRM.
6. Run base, IRM, or comparison inference.
```

Document implemented commands exactly:

```bash
python src/tokenize_data.py configs/example.yaml
python src/injected_train.py configs/example.yaml
python src/injected_inference.py \
  configs/example.yaml \
  --variant base
python src/injected_inference.py \
  configs/example.yaml \
  --variant irm
python src/injected_inference.py \
  configs/example.yaml \
  --variant compare
```

Document configuration ownership:

```text
Experiment configuration:
- selected provider and profile;
- IRM experiment choices;
- data, training, inference, runtime, and output choices.

Provider profile:
- model and tokenizer identifiers;
- architecture facts;
- provider-specific construction defaults.

Environment:
- credentials and secrets.
```

Add a provider-extension guide:

```python
class NewModelProvider(ModelProvider):
    def resolve_profile(self, profile_name):
        # Return model/tokenizer identifiers and architecture facts.
        ...

    def create_tokenizer(self, profile):
        ...

    def create_base_model(self, profile):
        ...

    def attach_irm(self, model, profile, irm_spec):
        # Keep all model-specific layer paths here.
        ...
```

Show registration through the shared composition root:

```python
def create_default_model_factory():
    registry = ModelRegistry()
    registry.register(
        "llama",
        LlamaProvider(...),
    )
    registry.register(
        "new_model",
        NewModelProvider(...),
    )
    return ModelFactory(registry)
```

State that adding a provider must not require changes to:

```text
InferenceRunner
CausalLMTrainingTask
DatasetPreparer
DataModule
ExperimentConfig
CheckpointIO
```

Explain base versus IRM bundles:

```text
Base bundle:
- no IRM module or hooks;
- inference and evaluation only.

IRM bundle:
- same model profile;
- provider-attached IRM;
- inference and IRM-only training.
```

Document current checkpoints as full state dictionaries and label IRM-only/versioned checkpoint storage as deferred future work.

Ensure no documentation tells users to paste credentials into source files.

## Validation

- Execute or dry-check every documented command against implemented argument parsing.
- Verify every referenced file and configuration key exists.
- Verify docs contain no deleted class/file as current behavior.
- Verify the provider guide follows repository code-style rules.
- Review `status.md`, mark Task 12 and the plan `[DONE]`, and set the actual in-progress task to awaiting approval only after all validation passes.

## Acceptance Criteria

- A new developer can run setup, data preparation, training, and all inference variants from documentation.
- Provider responsibilities and registration are complete and unambiguous.
- Configuration ownership is explained.
- No credential is present in examples.
- All documentation matches the completed code.
