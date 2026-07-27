# Configuration

## Loading and Creation

Legacy configuration utilities read flat YAML with `yaml.safe_load` and immediately
expose every top-level key as an attribute:

```python
configuration_dictionary = yaml.safe_load(configuration_file)
configuration = Struct(**configuration_dictionary)
```

`src/utils/data_utils.py:Struct` only updates `self.__dict__`. It performs no type,
required-key, range, cross-field, or unknown-key validation. Missing values therefore
fail later as `AttributeError`, invalid values fail in their eventual consumer, and
extra values remain accessible to every component.

The checked-in example is
`configs/Llama-2-7b-chat-hf_anger_60k_0-31.yaml`. The creation scripts call
`src/utils/create_config.py:create_config_dict` and serialize the resulting flat
dictionary with `write_config_file`.

## Legacy Checked-In Top-Level Fields

The checked-in flat YAML and its creation scripts remain for inactive legacy model
code. Production setup, data preparation, training, and inference do not consume
this shape. The table records historical consumers so the old workflow can be
traced.

| Group | Field | Legacy consumer |
| --- | --- | --- |
| Tokenizer | `tokenizer_type` | Training, tokenization, and `DataModule` choose `hf` or `sp`. |
| Tokenizer | `tokenizer_path` | Data tokenization and the SentencePiece runtime path. Legacy Hugging Face training instead loads `model_name`. |
| Tokenizer | `pad_id` | Placeholder overwritten after tokenizer construction; read by `IRM` only as part of the shared configuration surface. |
| Tokenizer | `vocab_size` | Overwritten for SentencePiece; read by `IRM`; the injected model vocabulary comes from `model_config`. |
| IRM | `IRM_layers` | `FeedForwardIRM.target_layers`; determines output width and decoder layers receiving deltas. |
| IRM | `loss_function_index` | Written by the configuration creator but not read by active source. |
| Paths | `default_root_dir` | Trainer/loggers/callbacks, validation/test text output, and tensor logger output. |
| Paths | `checkpoint_path` | Base checkpoint during legacy training. |
| Data | `dataset_dir` | Raw, split, and tokenized dataset paths. |
| Data | `dataset_name` | CSV and pickle filename stem. |
| Runtime | `accelerator` | Lightning `Trainer`. |
| Runtime | `num_nodes` | SLURM Lightning `Trainer` only. |
| Runtime | `num_workers` | All data loaders. |
| Runtime | `devices` | SLURM Lightning `Trainer` only. |
| Runtime | `use_slurm` | Chooses local or DDP/SLURM trainer construction. |
| Training | `log_every_n_steps` | Lightning `Trainer`. |
| Training | `check_val_every_n_epoch` | Present but its two trainer arguments are commented out. |
| Training | `val_check_interval` | Lightning `Trainer`. |
| Training | `batch_size` | Training, validation, and test data loaders. |
| Training | `gradient_accumulation_steps` | Lightning `accumulate_grad_batches`. |
| Training | `num_epochs` | Lightning `max_epochs`. |
| Training | `lr` | Adam optimizer for IRM parameters. |
| Training | `gamma` | Per-epoch `StepLR` multiplier. |
| Training | `seed` | `pytorch_lightning.seed_everything(..., workers=True)`. |
| Training | `early_stopping` | `EarlyStopping` patience for `val_loss`. |
| Training | `save_top_k` | `ModelCheckpoint`. |
| Training | `save_predictions_during_training` | Enables decoded validation prediction output. |
| Training | `regularize_loss` | Adds scaled L1 magnitude of the current IRM output to language-model loss. |
| Inference | `max_gen_len` | Used by the legacy injected model's Lightning `test_step`; standalone inference uses validated `inference.max_new_tokens`. |
| Logging | `do_logging` | Constructs the legacy diagnostic reporter outside `FeedForwardIRM`. |
| Logging | `experiment_name` | Tensor-logging output subdirectory. |
| Hugging Face | `from_pretrained` | Used by legacy wrappers in `src/lightning/`; not used by active injected construction. |
| Hugging Face | `model_name` | Legacy Hugging Face tokenizer and model loading during training. |
| Hugging Face | `model_config` | Passed to `transformers.LlamaConfig`; also supplies IRM hidden size, sequence length, and number of layers, and `DataModule` maximum length. |

## `model_config`

The nested keys in the checked-in YAML are `attention_bias`,
`attention_dropout`, `bos_token_id`, `eos_token_id`, `hidden_act`,
`hidden_size`, `initializer_range`, `intermediate_size`,
`max_position_embeddings`, `model_type`, `num_attention_heads`,
`num_hidden_layers`, `num_key_value_heads`, `pretraining_tp`, `rms_norm_eps`,
`rope_scaling`, `rope_theta`, `tie_word_embeddings`, `torch_dtype`,
`transformers_version`, `use_cache`, and `vocab_size`.

`src/utils/create_config.py:get_HF_config()` hardcodes these values for Llama 2 7B
and 13B, treating chat and non-chat names as the same architecture. Both profiles
override the original model context length with `max_position_embeddings: 128`.
The writer relies on YAML spellings stored as strings (`"true"`, `"false"`,
`".00001"`, and `"~"`) so the emitted YAML is parsed into booleans, a float, and
null. Any unrecognized model name raises `ValueError("Invalid model name specified.")`.

## Known Configuration Inconsistencies

- `create_config_dict` defaults `use_slurm` and several booleans to strings; their
  unquoted YAML output later becomes actual booleans.
- The checked-in `dataset_dir` contains `dataset/` while the repository directory is
  named `datasets/`, and it points at a machine-specific absolute path.
- Configuration construction creates parent directories as a side effect.
- Training and inference share keys that one of them does not need.
- Standalone legacy data preparation still uses the flat `Struct` path.

## Additive Validated Configuration

`src/configuration/` provides the immutable production configuration path. Setup,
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

Only `model` and `output` are required while loading. `runtime` receives defaults
when omitted; `irm`, `data`, `training`, and `inference` are optional because the
schema serves multiple entrypoints. Data preparation requires `data` and raises
`ConfigurationError("Data preparation requires a data section")` when it is
missing. Training requires `irm`, `data`, and `training` and names any missing
section before construction. The minimal example is
`configs/experiment.example.yaml`; a complete preparation and training example is
`configs/training.example.yaml`.

The model-factory input is deliberately limited to:

```text
ModelSpec(provider, profile, weights_path)
```

It contains no dataset, training, inference, runtime, or output fields. IRM
attachment receives the separate `IRMSpec`.

For the Llama provider, `model.profile` selects one of the entries in
`configs/model_profiles/llama.yaml`. The available names are
`llama2_7b_chat` and `llama2_13b_chat`. Each entry contains only the Hugging Face
model identifier, tokenizer identifier, and provider-owned architecture overrides.
Dataset paths, IRM layer choices, training settings, runtime devices, output paths,
and credentials remain outside provider profiles.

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
when required sections are absent, model identity strings are empty, IRM layers are
invalid, or numeric runtime/training constraints are invalid. Paths are converted to
`pathlib.Path` without requiring them to exist, allowing configuration creation
before artifacts are produced.

No validated or legacy YAML field stores a Hugging Face credential. Factory-backed
construction reads only the optional `HF_TOKEN` environment variable.
