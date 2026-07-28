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
`ExperimentConfig` dataclasses. YAML lists for IRM target layers and inference
prompts become tuples so collection contents are immutable as well.
`RuntimeSpec` contains only the local trainer accelerator, device count, node
count, and random seed. Cluster-environment selection is not part of the active
runtime configuration.

Only `model` and `output` are required while loading. `runtime` receives defaults
when omitted; `irm`, `data`, `training`, and `inference` are optional because the
schema serves multiple entrypoints. Data preparation requires `data` and raises
`ConfigurationError("Data preparation requires a data section")` when it is
missing. Training requires `irm`, `data`, and `training` and names any missing
section before construction. The minimal example is
`configs/experiment.example.yaml`; a complete Llama preparation and training
example is `configs/training.example.yaml`; and the complete GPT-2 workflow
example is `configs/gpt2.example.yaml`. The paper-informed
`configs/gpt2_anger_60k_all_layers.yaml` configuration uses the checked-in angry
60k dataset and injects into every GPT-2 transformer block; its experimental
rationale and evaluation procedure are documented in
`docs/gpt2_anger_experiment.md`.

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
settings and configured prompts come from
`InferenceSpec`; repeated command-line `--prompt` values override its prompt tuple.
IRM inference also passes `IRMSpec` to bundle construction and requires
`irm.checkpoint_path`. A setup checkpoint operation requires `model.weights_path`;
base inference loads it when supplied.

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
