# Training Pipeline

## Entrypoint and Preparation

Training is started from `src/`:

```bash
python3 injected_train.py ../configs/<configuration>.yaml
```

`src/injected_train.py:main` reads the YAML, prints all loaded fields, converts the
dictionary to `utils.data_utils.Struct`, and unconditionally calls
`tokenize_data(config)`. Consequently every training invocation re-splits the raw
CSV and overwrites its split CSV and tokenized pickle outputs before model training.

`train(config)` seeds Python/runtime workers through
`pytorch_lightning.seed_everything(config.seed, workers=True)`. It constructs either
the Hugging Face Llama tokenizer or the local SentencePiece tokenizer. For Hugging
Face, EOS is assigned as the pad token. It then constructs
`llama_models.injected_llama_for_causal.LlamaForCausalLM`, which is both the causal
language model and the Lightning module.

## Checkpoint Loading and Parameter Selection

Training loads the configured checkpoint on CPU and applies only matching base-model
entries:

```python
checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
model.load_state_dict(checkpoint["state_dict"], strict=False)

for parameter in model.parameters():
    parameter.requires_grad = False

injection_handle = model.get_injection_handle()
for parameter in injection_handle.parameters():
    parameter.requires_grad = True
```

The model is moved to CUDA only when `CUDA_VISIBLE_DEVICES` exists; otherwise it is
moved to CPU. The registered `FeedForwardIRM` follows that model move and performs
no environment or device selection of its own. The optimizer independently selects
only `model.get_injection_handle().parameters()`, using Adam with `lr`, followed by
a `StepLR` scheduler with step size 1 and `gamma`.

The handle returns the exact parameter iterator of the injection module. Loss
regularization also obtains the latest delta tensor through handle diagnostics
instead of reaching through `model.model.irm`.

## Data and Training Steps

`lightning.dataset.DataModule` opens the prepared train and validation pickle paths
and supplies dynamically padded `(input_ids, attention_mask, labels)` batches.
`LlamaForCausalLM.training_step` calls its own forward method with these tensors and
logs `train_loss` on both steps and epochs with distributed synchronization.

`validation_step` logs epoch `val_loss` and `exp(val_loss)` as
`val_perplexity`. If configured, it takes argmax logits, decodes the first batch
member, buffers the string, and appends epoch-prefixed strings to
`{default_root_dir}/validation_predictions.txt` at validation epoch end.

The causal model shifts logits and labels again inside its forward method before
cross-entropy. The labels supplied by `DataSet` are already next-token-shifted, so
the implemented path applies both dataset-level and model-level shifting.

## Trainer, Logging, and Callbacks

Both local and SLURM trainers configure:

- gradient accumulation from `gradient_accumulation_steps`;
- early stopping on minimum `val_loss`;
- a print callback for training start/end;
- CSV and TensorBoard loggers under `default_root_dir`;
- `ModelCheckpoint` under `{default_root_dir}/checkpoints`, named
  `model-{epoch}-{val_loss:.2f}`, keeping `save_top_k` minima;
- `max_epochs`, `log_every_n_steps`, `sync_batchnorm=True`, and
  `val_check_interval`.

The local trainer omits explicit `devices`, `num_nodes`, plugins, and strategy. The
SLURM branch additionally supplies `devices`, `num_nodes`, a
`SLURMEnvironment(requeue_signal=signal.SIGHUP)`, and `strategy="ddp"`.
`check_val_every_n_epoch` exists in configuration, but the corresponding argument is
commented out in both branches.

Lightning saves complete training checkpoints, not IRM-only artifacts. No test phase
is invoked by `injected_train.py`.
