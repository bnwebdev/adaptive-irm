# Configuration

## Validated Configuration

`src/configuration/` provides the immutable configuration path. Setup,
data preparation, training, and every standalone inference mode use it.

The public loader is:

```python
from pathlib import Path

from configuration import load_experiment_config

configuration = load_experiment_config(
    Path("../configs/experiment.example.yaml")
)
```

`load_experiment_config` parses YAML into frozen `ModelSpec`, `IRMSpec`, `DataSpec`,
`TrainingSpec`, `InferenceSpec`, `RuntimeSpec`, `OutputSpec`, and
`ExperimentConfig` dataclasses. Adaptive inference entries become frozen
`GenerationRequest` values, and signal-aware splitting uses the frozen
`SignalStratificationSpec`. YAML lists for IRM target layers, data signal columns,
inference prompts, requests, and request signals become tuples so collection
contents are immutable as well.
`InferenceSpec.dataset_path` is an optional `Path`, and `OutputSpec.file_path`
is the optional persisted comparison CSV destination. `OutputSpec.console`
controls terminal emission and defaults to `true`, preserving existing
configurations. `RuntimeSpec` contains only the local trainer accelerator, device
count, node count, and random seed. Cluster-environment selection is not part of
the active runtime configuration.

Only `model` and `output` are required while loading. `runtime` receives defaults
when omitted; `irm`, `data`, `training`, and `inference` are optional because the
schema serves multiple entrypoints. Data preparation requires `data` and raises
`ConfigurationError("Data preparation requires a data section")` when it is
missing. Training requires `irm`, `data`, and `training` and names any missing
section before construction. The minimal example is
`configs/experiment.example.yaml`; a complete Llama preparation and training
example is `configs/training.example.yaml`; and the complete GPT-2 workflow
example is `configs/gpt2.example.yaml`. The generic
`configs/adaptive_irm.example.yaml` demonstrates three ordered context signals,
signal-aware data splitting, and multiple adaptive inference requests. The
paper-informed
`configs/gpt2_anger_60k_all_layers.yaml` configuration uses the checked-in angry
60k dataset and injects into every GPT-2 transformer block; its experimental
rationale and evaluation procedure are documented in
`docs/gpt2_anger_experiment.md`.
`configs/gpt2_crisis_multi_signal_edge_inference.yaml` is the isolated inference
configuration for the complete binary five-signal edge-case panel. It preserves
the model, IRM, data, training, generation, and runtime values from
`configs/gpt2_crisis_5_signals_all_layers.yaml`, reads
`datasets/crisis/multi_signal_edge_input.csv`, and reserves
`datasets/crisis/multi_signal_edge_output.csv` for paired results.
The crisis target-count sweep has spaced 2-, 4-, 6-, 8-, and 10-target
configurations, plus early and late six-target variants. The existing
12-target configuration is its baseline. Two previously prepared five-target
variants remain available. These configurations keep the baseline training
and dataset settings, change `irm.target_layers`, and use distinct run and
comparison-output paths. See `docs/gpt2_crisis_experiment.md` for their exact
filenames, target sets, and evaluation workflow.

The older flat YAML file remains as historical experiment data, but supported
entrypoints do not consume it. The obsolete flat configuration generators have
been removed; new configurations should start from the validated examples.

The model-factory input is deliberately limited to:

```text
ModelSpec(provider, profile, weights_path, maximum_sequence_length)
```

It contains no dataset, training, inference, runtime, or output fields.
`maximum_sequence_length` is optional. When omitted or null, the selected
profile's maximum position count becomes the effective sequence length. A
positive integer may reduce that operational limit but cannot exceed the
profile limit. The override never changes provider-owned architecture values or
resizes positional embeddings. IRM attachment receives the separate `IRMSpec`.

For the Llama provider, `model.profile` selects one of the entries in
`configs/model_profiles/llama.yaml`. The available names are
`llama2_7b_chat` and `llama2_13b_chat`. Each entry contains only the Hugging Face
model identifier, tokenizer identifier, and provider-owned architecture overrides.
Dataset paths, IRM layer choices, training settings, runtime devices, output paths,
and credentials remain outside provider profiles.

For the GPT-2 provider, use `model.provider: gpt2` and
`model.profile: gpt2_base`. The profile in
`configs/model_profiles/gpt2.yaml` selects `openai-community/gpt2` and records its
pretrained 768 hidden size, 12 layers, 12 attention heads, 1024 maximum positions,
and 50,257-token vocabulary. A smaller experiment
`maximum_sequence_length` remains an operational limit and does not reduce GPT-2's
learned positional-embedding configuration. GPT-2 base bundles, IRM bundles, and
tokenizer-only construction are supported. Omitting the override selects the
1024-token profile limit. The checked-in example uses 128 for practical training
memory use.

`ModelFactory` consumes `ModelSpec` and resolves the selected provider profile. It
does not receive the experiment's data, training, inference, runtime, or output
sections. Setup, data preparation, training, and every inference mode pass
`configuration.model` to the factory. Data preparation calls only
`ModelFactory.create_tokenizer`; it does not create a base or IRM model. Training
separately passes `IRMSpec` for IRM attachment and sends the remaining typed
sections only to their corresponding runner components. Inference generation
settings and configured prompts or requests come from `InferenceSpec`; repeated
command-line `--prompt` and positionally paired `--signals` values provide
overrides.
IRM inference also passes `IRMSpec` to bundle construction and requires
`irm.checkpoint_path`. A setup checkpoint operation requires `model.weights_path`;
base inference loads it when supplied.

## Adaptive Context-Signal Contract

`irm.signal_dimension` declares the number of experiment-defined context-signal
neurons. It is a non-negative integer and defaults to `0`. The zero default is the
ordinary IRM configuration: existing YAML files do not need signal fields, and
their parsed data and inference collections receive empty signal defaults.

When a data section accompanies a positive signal dimension,
`data.signal_columns` must list exactly that many unique, non-empty CSV column
names. Their YAML order defines the signal-vector order; the configuration layer
does not assign domain semantics to them. Optional signal-aware splitting has one
public setting:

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

`data.signal_stratification.enabled` defaults to `false`. It cannot be enabled
for a zero-dimensional IRM or without configured signal columns. When disabled,
dataset preparation retains the seeded random split. When enabled, preparation
uses the deterministic multilabel signal-aware behavior documented in
`docs/data_pipeline.md`.

Adaptive inference values use `inference.requests` instead of
`inference.prompts`:

```yaml
inference:
  requests:
    - prompt: "Assess the current conditions."
      signals: [0.8, 0.0, 0.3]
```

Each request requires a non-empty prompt and an explicit signal list whose length
matches `irm.signal_dimension`. Signal values must be numeric, finite, and within
the inclusive range `[0, 1]`; booleans are not numeric signals. The loader never
clamps, pads, truncates, or infers a vector. `inference.prompts` and
`inference.requests` cannot appear together. Prompt-only inference remains valid
when the dimension is zero, while prompt values for a positive dimension must be
expressed as requests so no adaptive execution can omit its context.

For dataset-driven inference, `inference.dataset_path` is a third input form and
cannot be combined with configured `prompts` or `requests`:

```yaml
inference:
  dataset_path: datasets/crisis/comparison_input.csv
  max_new_tokens: 32
  do_sample: false

output:
  root_directory: runs/crisis
  experiment_name: crisis
  console: false
  file: runs/crisis/comparison.csv
```

The input CSV header must be exactly `question` followed by
`data.signal_columns` in configured order. Zero-signal dataset inference requires
only `question`. Every question must be non-empty, every adaptive value must be a
finite number in `[0, 1]`, and the file must contain at least one data row. A
positive `irm.signal_dimension` requires a `data` section so the column names are
defined. Repeated command-line `--prompt` values continue to override the
configured dataset input for an individual invocation.

`output.console` defaults to `true`. It controls generated response bodies, not
the concise start, periodic progress, completion, and file-written messages.
`output.file` is optional and currently persists only `--variant compare`
results. At least one destination must be enabled. The comparison CSV contains
`question`, `base_response`, `irm_response`, then the configured signal columns.
The two response columns contain newly generated text only, without the shared
prompt prefix.

Signal columns, enabled stratification, and requests require an `irm` section.
Configuration files that omit `irm` retain their existing prompt-only behavior.
The injection module and handle can now execute a controlled model call with a
validated context-signal tensor, and adaptive prepared datasets retain normalized
vectors beside their tokenized rows. Training batches supply those matrices to
each training and validation forward. The inference entrypoint supplies one
request vector across the complete generation call and clears it before the next
request.

Code that receives signal sequences outside YAML parsing can reuse
`configuration.validate_context_signals`. It returns an immutable float tuple and
uses a caller-provided location in errors for wrong dimensions, invalid types,
non-finite values, and values outside `[0, 1]`.

`configuration.load_yaml_mapping` is the shared YAML reader used by both the
experiment loader and model-profile resolver. It requires a mapping at the document
root and reports invalid YAML through `ConfigurationError`.

The loader raises `configuration.ConfigurationError` while reading configuration
when required sections are absent, model identity strings are empty, the model
sequence override is not a positive non-boolean integer or null, IRM layers are
invalid, or numeric runtime/training constraints are invalid. An override above
the resolved profile limit is rejected by `ModelFactory` before tokenizer or
model construction. Paths are converted to `pathlib.Path` without requiring
them to exist, allowing configuration creation before artifacts are produced.

No validated or legacy YAML field stores a Hugging Face credential. Factory-backed
construction reads only the optional `HF_TOKEN` environment variable. Llama
profiles refer to gated models that require access; the public GPT-2 checkpoint
normally does not require authentication. With no environment token, providers
pass `None` and Hugging Face may use its saved login state.
