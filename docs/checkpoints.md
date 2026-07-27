# Checkpoints

## Base Checkpoint

`src/setup.py` accepts a validated experiment configuration path:

```bash
cd src
python3 setup.py ../configs/experiment.example.yaml
```

The script constructs a base bundle through the registered `ModelFactory`. The selected
model profile supplies the Hugging Face model and tokenizer identifiers and the
architecture overrides. `model.weights_path` supplies the output path; its parent
directory is created when necessary.

The saved value remains a plain PyTorch dictionary containing a single `state_dict`
entry:

```python
torch.save(
    {"state_dict": base_bundle.model.state_dict()},
    configuration.model.weights_path,
)
```

It is not a complete Lightning training checkpoint. Authentication is read only
from the `HF_TOKEN` environment variable by the Llama provider. When the variable
is absent, Hugging Face receives `None` and may use its saved login state.

Training constructs the larger injected model and loads this base dictionary with:

```python
model.load_state_dict(checkpoint["state_dict"], strict=False)
```

`strict=False` permits injected-only IRM parameters to remain at initialization and
permits unmatched entries without raising. The code does not inspect or report the
returned missing and unexpected key lists.

## Trained Injected Checkpoint

`src/injected_train.py` configures PyTorch Lightning `ModelCheckpoint` at:

```text
{default_root_dir}/checkpoints/model-{epoch}-{val_loss:.2f}.ckpt
```

It monitors minimum `val_loss`, saves once per epoch, and retains `save_top_k`
checkpoints. These are full Lightning checkpoints and include a `state_dict` for the
entire injected causal model in addition to Lightning metadata and optimizer/scheduler
state. Freezing the base model prevents its update but does not omit its weights from
the checkpoint.

The canonical IRM parameters are identifiable by keys beginning with:

```text
model.irm.network.
```

The sequential network's parameterized layers are indices `0`, `2`, `4`, `6`, and
`8`, each with `weight` and `bias`. Because the same IRM module is also registered
on every `InjectedLlamaDecoderLayer`, a state dictionary can additionally expose
aliased paths beginning `model.layers.<layer>.irm.network.`. Consumers should
not infer an IRM-only file format from either prefix; current checkpoints contain
the full model.

`FeedForwardIRM` translates the previous `basic_forward` key segment to `network`
during state loading. Existing injected checkpoints using canonical or aliased
`basic_forward` paths therefore remain loadable even though newly saved state
dictionaries use the clearer `network` name.

## Factory IRM State

The factory IRM path attaches one `FeedForwardIRM` to the ordinary
Hugging Face Llama model at `model.model.irm`. This placement preserves canonical
state-dictionary keys beginning with:

```text
model.irm.network.
```

Unlike the legacy copied decoder, provider hooks reference the shared module without
registering it beneath each decoder layer. A newly created factory IRM state
dictionary therefore has no `model.layers.<layer>.irm.*` aliases. Base bundles have
neither IRM keys nor injection hooks.

Production IRM inference now uses this factory-created bundle. Training still uses
the legacy injected model until its later migration task.

## Model-Independent Checkpoint I/O

`CheckpointIO` loads and saves `ModelBundle` state without knowing its provider.
Saving retains the existing wrapper and creates the destination parent directory:

```python
torch.save(
    {"state_dict": model_bundle.model.state_dict()},
    checkpoint_path,
)
```

Loading accepts either that wrapper or a plain state dictionary and always maps
storage to CPU. It uses `strict=False` to collect diagnostics, then raises when the
resolved model has missing or invalid unexpected keys. IRM loading permits only the
legacy extra aliases under `model.layers.<layer>.irm.*`; provider-backed inference
uses the canonical `model.irm.*` registration.

Variant validation prevents a base bundle from loading canonical IRM state. An IRM
bundle requires at least one key beginning with `model.irm.` before model loading,
so a base-only checkpoint cannot silently run as an untrained IRM model.

During inference, base mode loads `model.weights_path` when supplied. IRM and compare
modes require and load `irm.checkpoint_path`. The current files remain full model
state dictionaries; there is no IRM-only checkpoint format or checkpoint conversion.

## Generic Training Task State

The additive `CausalLMTrainingTask` retains model-level state keys by delegating
`state_dict()` and `load_state_dict()` directly to its bundled language model.
Wrapping a factory IRM bundle therefore does not add a `language_model.` prefix:
canonical IRM keys continue to begin with `model.irm.network.`.

The generic task still exposes the full language-model state dictionary even though
`IRMFreezePolicy` makes only injection-handle parameters trainable. It does not
introduce an IRM-only checkpoint shape. Production checkpoint saving remains on the
legacy Lightning path until Task 9 connects the generic task to the trainer.
