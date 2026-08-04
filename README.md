# Injectable Alignment Model

The Injectable Realignment Model (IRM) is a trainable feed-forward network that
modifies selected hidden states during a language-model forward pass. The base
language-model parameters remain frozen during IRM training.

The active runtime supports Llama 2 and GPT-2 base through provider-owned model
profiles. `ModelFactory` constructs the Hugging Face tokenizer and either a base
or IRM-enabled model bundle. IRM attachment uses provider-owned forward hooks;
the repository does not maintain copied model implementations.

| Provider | Profiles | Default sequence limit | IRM registration and hook point |
| --- | --- | --- | --- |
| `llama` | `llama2_7b_chat`, `llama2_13b_chat` | 128 | `model.irm`; deltas enter before target `post_attention_layernorm` |
| `gpt2` | `gpt2_base` | 1024 | `transformer.irm`; deltas enter before target `ln_2` |

`model.maximum_sequence_length` may select a smaller operational limit. It does
not resize pretrained positional embeddings and cannot exceed the profile limit.

## Quick Start

Run all commands from the repository root.

### 1. Install Dependencies

The project targets Python 3.10:

```bash
mamba create -n irm python=3.10
mamba activate irm
pip install -r requirements.txt
```

### 2. Authenticate with Hugging Face

For Llama, request access to the selected gated model. Providers pass the optional
`HF_TOKEN` environment variable to Hugging Face; when it is absent, Hugging Face
may use an existing saved login. Public GPT-2 normally needs no credential. Do
not put credentials in Python files, YAML, documentation, or Git.

### 3. Create an Experiment Configuration

Save the following minimal training configuration as `configs/example.yaml`.
Paths are interpreted from the directory in which the command runs, so these
values assume the repository root:

```yaml
model:
  provider: llama
  profile: llama2_7b_chat
  weights_path: default_checkpoints/Llama-2-7b-chat-hf.ckpt

irm:
  source_layer: 0
  target_layers:
    - 1

data:
  directory: datasets/anger_QA_7b_60k
  name: anger_60k

training: {}

inference:
  prompts:
    - "How many apples can fit in a basket?"

output:
  root_directory: runs/example
  experiment_name: example
```

The checked-in `configs/training.example.yaml` shows every common training
setting. `configs/experiment.example.yaml` is a smaller setup and base-inference
example. `configs/gpt2.example.yaml` is a complete GPT-2 setup, preparation,
training, and inference example. Its 128-token operational limit reduces
practical training memory use; omitting the field selects GPT-2's native
1024-token profile limit without changing its learned position embeddings.
`configs/adaptive_irm.example.yaml` demonstrates a generic three-signal adaptive
workflow with signal-aware splitting and per-prompt inference vectors.
For a paper-informed, all-layer GPT-2 alignment run, use
`configs/gpt2_anger_60k_all_layers.yaml` and follow
`docs/gpt2_anger_experiment.md`.

Download the selected Hugging Face model and save its base state dictionary at
`model.weights_path`:

```bash
python src/setup.py configs/example.yaml
```

### 4. Prepare Data

Preparation uses the tokenizer selected by `ModelFactory` and creates the train,
validation, and test pickle files expected by training:

```bash
python src/tokenize_data.py configs/example.yaml
```

Preparation reuses a complete set of prepared files. Pass `--force` to rebuild
all three splits.

Adaptive preparation selects ordered context values from explicitly configured
CSV columns. For example:

```yaml
irm:
  source_layer: 0
  target_layers: [1]
  signal_dimension: 3

data:
  directory: datasets/crises
  name: crisis_prompts
  signal_columns: [flood, wildfire, hurricane]
  signal_stratification:
    enabled: true
```

The corresponding CSV must contain `text`, `flood`, `wildfire`, and `hurricane`.
Every signal must be finite and within `[0, 1]`. Adaptive pickles add an ordered
`Context_Signals` vector beside each row's `Index` and `Tokenized_Data`; ordinary
zero-signal preparation keeps the existing two-column schema. Signal-aware
splitting is optional and approximately preserves per-signal activity, coarse
severity ranges, and zero/one/multiple-active proportions across the 90/5/5
splits. It fails explicitly when the dataset or a derived group is too rare for
the five-percent splits.

### 5. Train the IRM

```bash
python src/injected_train.py configs/example.yaml
```

Training initializes the IRM bundle from `model.weights_path`, freezes the base
language model, and writes Lightning checkpoints under
`runs/example/checkpoints/`. After training, add the chosen checkpoint to the
`irm` section before IRM or comparison inference:

```yaml
irm:
  source_layer: 0
  target_layers:
    - 1
  checkpoint_path: runs/example/checkpoints/model-<epoch>-<val_loss>.ckpt
```

For adaptive prepared data, each batch carries its ordered floating signal matrix.
The ordinary language-model loss trains the corresponding first-layer IRM weights;
signal values remain fixed inputs and base-model parameters remain frozen.

### 6. Run Inference

The same entrypoint supports base, IRM, and side-by-side comparison inference:

```bash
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

Repeat `--prompt "..."` to override `inference.prompts`. Base mode loads
`model.weights_path` when configured. IRM and compare modes require
`irm.checkpoint_path`.

Adaptive configurations use `inference.requests`, or paired CLI overrides:

```bash
python src/injected_inference.py \
  configs/adaptive_irm.example.yaml \
  --variant irm \
  --prompt "Describe the supplied context" \
  --signals 0.8,0.0,0.3
```

Repeat both options for multiple requests. Their occurrence counts must match,
and each signal vector must match `irm.signal_dimension`. Compare mode sends the
same prompt and generation arguments to both branches, but context signals only
to the IRM branch. Existing zero-signal prompt-only commands remain unchanged.

## Configuration Ownership

Configuration is intentionally divided by responsibility:

- Experiment configuration selects the provider and profile and owns IRM
  experiment choices plus data, training, inference, runtime, and output choices.
- A provider profile owns model and tokenizer identifiers, architecture facts, and
  provider-specific construction defaults. Profiles live in
  `configs/model_profiles/llama.yaml` and `configs/model_profiles/gpt2.yaml`.
- The environment owns credentials and secrets. Both providers read only the
  optional `HF_TOKEN` variable and otherwise leave authentication to the saved
  Hugging Face login state.

`ModelFactory` receives the experiment's `ModelSpec` and, for an IRM bundle, its
separate `IRMSpec`. Dataset, training, inference, runtime, and output settings do
not cross the model-construction boundary.

## Base and IRM Bundles

A base bundle contains the provider-created model, tokenizer, and resolved
profile. It has no IRM module or hooks and supports inference and evaluation only.

An IRM bundle uses the same model profile and adds a provider-attached IRM plus
its public `InjectionHandle`. It supports inference and IRM-only training; the
base language-model parameters remain frozen.

Llama registers its shared IRM at `model.model.irm`, which yields checkpoint keys
beginning `model.irm.network.`. GPT-2 registers it at
`model.transformer.irm`, which yields keys beginning
`transformer.irm.network.`. `CheckpointIO` discovers this path through the
registered injection module rather than branching on the provider name.

## Adding a Model Provider

A provider owns every model-family-specific detail: profile resolution, tokenizer
and model construction, layer validation, IRM placement, and hook installation.
Keep model-specific layer paths inside the provider or its dedicated controller.
A new provider implements the existing interface in its own file:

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

Add a provider-owned profile resolver and profile configuration, then register
the provider in the shared composition root,
`src/model_factory/create_model_factory.py`:

```python
def create_model_factory():
    registry = ModelRegistry()
    registry.register(
        "llama",
        LlamaProvider(...),
    )
    registry.register(
        "gpt2",
        GPT2Provider(...),
    )
    registry.register(
        "new_model",
        NewModelProvider(...),
    )
    return ModelFactory(registry)
```

Adding a provider must not require changes to:

```text
InferenceRunner
CausalLMTrainingTask
DatasetPreparer
DataModule
ExperimentConfig
CheckpointIO
```

If one of those components needs a model-family-specific layer path or
construction rule, that responsibility belongs behind the provider boundary
instead.

## Checkpoints

Setup and `CheckpointIO.save` write a dictionary containing the full model state
under `state_dict`. Lightning training checkpoints also retain the full injected
model state, along with Lightning and optimizer metadata. Although only IRM
parameters are trainable, current checkpoint files are not IRM-only artifacts.

IRM-only storage, checkpoint versioning, and conversion are deferred future work.
See `docs/checkpoints.md` for loading rules and compatibility details.

## Repository Areas

- `configs/` contains experiment examples and model-provider profiles.
- `datasets/` contains raw datasets and prepared data generated by the tokenization
  command.
- `runs/` is the output location for logs, predictions, and training checkpoints.
- `src/model_factory/` owns model and tokenizer construction.
- `src/injection/` defines the model-independent IRM contract.
- `src/training/`, `src/inference/`, and `src/data_preparation/` implement the
  supported workflows.
- `docs/` documents configuration, architecture, data, training, inference, and
  checkpoint behavior.
- `synthetic_data_generator/` is an independent dataset-generation workflow.
