# Training Pipeline

## Entrypoint and Configuration

Training is started from the repository root with a validated experiment
configuration:

```bash
python3 src/injected_train.py configs/training.example.yaml
```

`src/injected_train.py` only parses the configuration path and calls
`training.train.train`. The runner loads `ExperimentConfig` and requires the `irm`,
`data`, and `training` sections. A missing section fails before model construction
with an error that names the section.

Training then validates the three `PreparedDatasetPaths`. If any are missing, it
raises `MissingPreparedDatasetError` before seeding or model construction. The
error lists the missing paths and directs the user to run:

```bash
python src/tokenize_data.py path/to/training.yaml
```

Training never creates or modifies raw, split, or tokenized data. Preparation is a
separate, idempotent workflow documented in `docs/data_pipeline.md`.

After validation, the runner seeds Lightning and its workers from `runtime.seed`,
then creates an IRM `ModelBundle` through the public `ModelFactory`. Production
training therefore has no concrete Llama or GPT-2 imports and no direct access to
`model.model.irm` or `model.transformer.irm`. Provider-specific model construction
and IRM hook attachment remain inside the selected provider.

## Checkpoint Initialization

`training.select_input_checkpoint` chooses `irm.checkpoint_path` when supplied and
otherwise uses `model.weights_path`. `CheckpointIO` loads the selected state
dictionary on CPU with `strict=False`.

An IRM checkpoint must contain state beneath the attached module's discovered
canonical prefix: `model.irm.*` for Llama or `transformer.irm.*` for GPT-2. When
training starts from `model.weights_path`, the runner explicitly allows only the
newly attached canonical IRM keys to remain missing. Inference retains strict
IRM-state validation. Other missing or unexpected checkpoint keys still fail.

## Data Module and Training Task

`lightning.dataset.DataModule` receives only:

```python
DataModule(
    data_spec=configuration.data,
    tokenizer=model_bundle.tokenizer,
    maximum_sequence_length=model_bundle.maximum_sequence_length,
    signal_dimension=configuration.irm.signal_dimension,
)
```

It builds prepared paths from `DataSpec`, reads tokenizer special-token identifiers,
and supplies `(input_ids, attention_mask, labels)` batches for a zero-signal IRM.
For a positive dimension it requires the prepared `Context_Signals` vectors and
adds a floating `[batch_size, signal_dimension]` matrix as the fourth batch tensor.
All tensors are truncated or padded as applicable to the bundle's effective
sequence length. That length is the profile limit when
`model.maximum_sequence_length` is omitted, or a validated smaller experiment
override when configured. The override does not resize model positional
embeddings. `DataModule` does not read YAML, a legacy `Struct`, or model
architecture dictionaries.

`training.CausalLMTrainingTask` wraps the factory bundle. `IRMFreezePolicy` freezes
the full language model and enables exactly the parameters exposed by the bundle's
`InjectionHandle`. Adam receives that same parameter list and the configured
learning rate; an epoch-level `StepLR` uses `learning_rate_gamma`.

Training and validation accept only the ordinary three-tensor batch or the adaptive
four-tensor batch. Each forward opens one `InjectionHandle.use_context_signals`
scope: ordinary batches bind `None`, while adaptive batches bind the complete
matrix. Scope exit clears the values even when the language-model forward raises,
so no later batch can reuse them. The IRM broadcasts each matrix row only across
that row's token positions. Signals remain fixed inputs; the ordinary causal-model
loss backpropagates into the signal-connected columns of the IRM's first linear
weight, which are already part of the existing IRM-only optimizer. No signal
embedding, loss, or optimizer group is introduced, and base-model parameters stay
frozen.

Training logs `train_loss`. Validation logs `val_loss` and `val_perplexity`, then
returns detached argmax token IDs. `ValidationPredictionWriter` owns optional
prediction decoding and appends results to:

```text
{output.root_directory}/validation_predictions.txt
```

`DataSet` supplies labels identical to its unpadded model-token sequence. The
Hugging Face causal model applies the only causal loss shift, so the logit at each
position is supervised by the immediately following token. During collation,
artificial padding labels become `-100` and therefore do not contribute to loss;
real terminal EOS labels remain supervised.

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
