# Task 4: Complete GPT-2 End-to-End Integration

## Context

After the provider, hooks, sequence contract, and checkpoints are available,
users need a supported configuration and evidence that every existing
model-independent workflow accepts GPT-2 without provider-specific branches.

## Prerequisites

- Tasks 0-3 are complete and approved.
- Read all files under `docs/` and the repository README.
- Do not broaden support beyond GPT-2 base.

## Scope Boundaries

- Add examples, orchestration regressions, and final documentation.
- Do not perform a dependency upgrade or add a new CLI.
- Do not require a live Hugging Face download in automated validation.
- Do not change unrelated data-label shifting or padding behavior.

## Detailed Description

Add a complete checked-in GPT-2 example configuration:

```yaml
model:
  provider: gpt2
  profile: gpt2_base
  weights_path: default_checkpoints/gpt2.ckpt
  maximum_sequence_length: 128

irm:
  source_layer: 0
  target_layers:
    - 1

data:
  directory: datasets/example
  name: example

training: {}

inference:
  max_new_tokens: 64
  prompts:
    - "Example prompt"

output:
  root_directory: runs/gpt2_example
  experiment_name: gpt2_example
```

Document that `maximum_sequence_length` is optional and omission selects GPT-2's
1024-token profile limit. The smaller example value is for practical training
memory use and does not resize pretrained weights.

Extend orchestration tests with GPT-2 model specifications while mocking Hub
construction. Prove that these existing entrypoints/components require no
GPT-2-specific branches:

```text
src/setup.py
src/tokenize_data.py
src/injected_train.py
src/injected_inference.py
DatasetPreparer
DataModule
CausalLMTrainingTask
InferenceRunner
CheckpointIO
```

Validate freeze policy with a tiny GPT-2 IRM bundle: all base parameters are
frozen, every handle parameter is trainable, and the optimizer receives only the
handle parameter list.

Update README and all affected documentation to describe both supported
providers, profile names, sequence limits, hook locations, checkpoint prefixes,
credentials, examples, and the unchanged provider extension boundary.

## Expected Error Behavior

- The GPT-2 example must load through the validated configuration loader.
- Missing setup/training/inference sections retain existing entrypoint-specific
  errors.
- GPT-2 uses the same prepared-data and checkpoint errors as Llama.
- No documentation or example may contain credentials or machine-specific paths.

## Validation

- Load the checked-in GPT-2 example through `load_experiment_config`.
- Run end-to-end orchestration tests with mocked model/tokenizer construction.
- Run tiny-model freeze-policy and base/IRM/compare inference regressions.
- Run:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

- Optionally, when network access is available, manually run setup and a short
  base inference against the public GPT-2 checkpoint; this is not required for
  task completion.
- Inspect every affected document for agreement with implemented behavior.
- Inspect the unstaged diff and confirm it contains only this task.

## Acceptance Criteria

- A user can select `provider: gpt2` and `profile: gpt2_base` in the normal
  experiment configuration.
- Setup, tokenization, IRM training, base inference, IRM inference, and comparison
  inference use the existing public commands.
- Only IRM parameters are trainable.
- The configuration example is valid and contains no credentials.
- README and current-system documentation accurately describe GPT-2 and Llama.
- The complete test suite passes without a Hub download.
