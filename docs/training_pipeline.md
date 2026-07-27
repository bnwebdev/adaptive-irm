# Training Pipeline

## Entrypoint and Configuration

Training is started from `src/` with a validated experiment configuration:

```bash
python3 injected_train.py ../configs/training.example.yaml
```

`src/injected_train.py` only parses the configuration path and calls
`training.train.train`. The runner loads `ExperimentConfig` and requires the `irm`,
`data`, and `training` sections. A missing section fails before model construction
with an error that names the section.

The runner seeds Lightning and its workers from `runtime.seed`, then creates an IRM
`ModelBundle` through the public `ModelFactory`. Production training therefore has
no concrete Llama or tokenizer imports and no direct access to `model.model.irm`.
Provider-specific model construction and IRM hook attachment remain inside the
selected provider.

## Checkpoint Initialization

`training.select_input_checkpoint` chooses `irm.checkpoint_path` when supplied and
otherwise uses `model.weights_path`. `CheckpointIO` loads the selected state
dictionary on CPU with `strict=False`.

An IRM checkpoint must contain canonical `model.irm.*` state. When training starts
from `model.weights_path`, the runner explicitly allows only the newly attached
`model.irm.*` keys to remain missing. Inference retains strict IRM-state validation.
Other missing or unexpected checkpoint keys still fail.

## Temporary Data Compatibility

Task 9 retains automatic preparation only as a compatibility path.
`temporarily_prepare_legacy_data_when_missing` first checks the expected train,
validation, and test pickle paths. It does nothing when all three exist. If any are
missing, it reuses the factory bundle tokenizer to split and tokenize the raw CSV.

This temporary path preserves the legacy validation/test source mapping documented
in `docs/data_pipeline.md`. Task 10 will replace it with an explicit preparation
entrypoint and remove all preparation from training.

## Data Module and Training Task

`lightning.dataset.DataModule` receives only:

```python
DataModule(
    data_spec=configuration.data,
    tokenizer=model_bundle.tokenizer,
    maximum_sequence_length=(
        model_bundle.profile.maximum_sequence_length
    ),
)
```

It builds prepared paths from `DataSpec`, reads tokenizer special-token identifiers,
and supplies dynamically padded `(input_ids, attention_mask, labels)` batches. It
does not read YAML, a legacy `Struct`, or model architecture dictionaries.

`training.CausalLMTrainingTask` wraps the factory bundle. `IRMFreezePolicy` freezes
the full language model and enables exactly the parameters exposed by the bundle's
`InjectionHandle`. Adam receives that same parameter list and the configured
learning rate; an epoch-level `StepLR` uses `learning_rate_gamma`.

Training logs `train_loss`. Validation logs `val_loss` and `val_perplexity`, then
returns detached argmax token IDs. `ValidationPredictionWriter` owns optional
prediction decoding and appends results to:

```text
{output.root_directory}/validation_predictions.txt
```

The existing dataset/model double shift remains unchanged: `DataSet` creates
next-token-shifted labels, and the Hugging Face causal model applies its standard
loss shift again.

## Local Trainer, Logging, and Callbacks

`training.create_trainer` constructs one local Lightning `Trainer` with:

- accelerator and device count from `RuntimeSpec`;
- configured gradient accumulation, epochs, validation interval, and logging
  interval;
- `EarlyStopping` on minimum `val_loss`;
- the training start/end print callback;
- `ModelCheckpoint` under
  `{output.root_directory}/checkpoints/model-{epoch}-{val_loss:.2f}`;
- the validation prediction writer;
- CSV and TensorBoard loggers under `output.root_directory`.

There is no SLURM environment plugin, DDP strategy, or multi-node trainer branch.
CPU, Apple Silicon, and CUDA selection is delegated to Lightning through
`runtime.accelerator` and `runtime.devices`.

Lightning saves complete training checkpoints. `CausalLMTrainingTask` delegates
state loading and saving to its language model so keys remain model-level and do
not receive a `language_model.` prefix. No test phase is invoked by the entrypoint.
