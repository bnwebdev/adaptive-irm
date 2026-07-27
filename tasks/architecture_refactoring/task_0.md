# Task 0: Document the Current Implementation

## Context

Before changing architecture, create an accurate description of the system that exists on the current branch. These documents will be read during every later planning and implementation task and updated as behavior migrates.

This task documents current behavior only. It must not describe the desired provider/factory architecture as if it already exists.

## Scope

Create these documentation files:

```text
docs/project_overview.md
docs/configuration.md
docs/model_architecture.md
docs/training_pipeline.md
docs/inference_pipeline.md
docs/data_pipeline.md
docs/checkpoints.md
```

Do not modify production Python files, configuration files, dependencies, datasets, or checkpoints.

## Detailed Description

### Project overview

Document:

- how dependencies are installed from `requirements.txt`;
- that scripts are currently run from `src/`;
- the roles of `configs/`, `datasets/`, `runs/`, `src/lightning/`, `src/llama_models/`, `src/sp_tokenizer/`, and `src/utils/`;
- the supported current model family and tokenizer alternatives;
- the absence or presence of package/build/test configuration.

Include the current workflow:

```text
setup.py
  → download Llama tokenizer and base weights
  → save {"state_dict": model.state_dict()} checkpoint

create_*_config.py
  → write flat YAML

injected_train.py
  → tokenize/split data
  → construct injected Llama
  → load checkpoint
  → freeze base weights
  → train IRM

injected_inference.py
  → construct selected model branch
  → load checkpoint
  → generate outputs
  → request IRM logging
```

### Configuration

List every top-level field in the checked-in YAML and identify its current consumer. Group fields by tokenizer, IRM, paths, data, runtime, training, inference, logging, and Hugging Face model configuration.

Explain that YAML is loaded into `Struct` without validation:

```python
configuration_dictionary = yaml.safe_load(configuration_file)
configuration = Struct(**configuration_dictionary)
```

Document how `get_HF_config()` currently hardcodes Llama-2 7B and 13B architecture values.

### Model architecture

Describe:

- the base copied Llama model;
- `InjectedLlamaModel`;
- `InjectedLlamaDecoderLayer`;
- `IRM`;
- `LlamaForCausalLM` combining Hugging Face and Lightning behavior.

Document the exact IRM sequence:

```text
layer 0 attention output + residual
  → IRM feed-forward network
  → reshape into one delta per configured target layer
  → add target delta after attention residual
  → continue into target layer MLP
```

Include current tensor-shape pseudocode:

```python
raw_output = irm_network(source_hidden_states)
layer_deltas = raw_output.view(
    batch_size,
    sequence_length,
    hidden_size,
    number_of_target_layers,
)
```

### Training pipeline

Trace the call sequence from `injected_train.py` through tokenizer construction, checkpoint loading, parameter freezing, `DataModule`, trainer construction, training/validation steps, optimizer configuration, callbacks, and checkpoint writing.

Explicitly document:

```python
for parameter in model.parameters():
    parameter.requires_grad = False

for parameter in model.model.irm.parameters():
    parameter.requires_grad = True
```

Document local versus SLURM trainer differences.

### Inference pipeline

Document `hf_load`, `static_load`, `irm_load`, and `irm_deactivated`, even if only one is currently selected by the hardcoded list.

Describe prompt tokenization, generation arguments, decoding, device selection, and IRM logging.

### Data pipeline

Document CSV input requirements, split proportions, random seed, tokenized pickle output locations, padding, masks, shifted labels, and maximum sequence length.

Call out the current train/validation/test path mapping exactly as implemented, including any naming mismatch. Do not silently correct it in documentation.

### Checkpoints

Document:

- base checkpoint structure;
- full injected model checkpoint structure;
- how `strict=False` is used;
- where Lightning writes checkpoints;
- which state-dictionary keys identify IRM parameters;
- that checkpoint modernization is deferred.

## Validation

- Cross-check every document against current source files.
- Use source paths and symbol names so readers can locate the implementation.
- Search documentation for claims about factories/providers and ensure they are clearly labelled as future work, not current behavior.
- Confirm that only files under `docs/`, `status.md`, and this task’s tracking metadata change.

## Acceptance Criteria

- All seven current-state documents exist.
- Training, inference, data, configuration, architecture, and checkpoints are traceable from entrypoint to output.
- Known inconsistencies are documented rather than corrected.
- No production behavior changes.
- `status.md` marks Task 0 `[DONE]` only after the documents are complete.
