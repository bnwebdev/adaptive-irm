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

The directly callable factory IRM path attaches one `FeedForwardIRM` to the ordinary
Hugging Face Llama model at `model.model.irm`. This placement preserves canonical
state-dictionary keys beginning with:

```text
model.irm.network.
```

Unlike the legacy copied decoder, provider hooks reference the shared module without
registering it beneath each decoder layer. A newly created factory IRM state
dictionary therefore has no `model.layers.<layer>.irm.*` aliases. Base bundles have
neither IRM keys nor injection hooks.

Task 6 does not change production checkpoint loading or saving. Factory-created IRM
bundles expose the correct state through `model.state_dict()` for validation and for
the later model-independent checkpoint workflow.

## Loading During Inference

The migrated `static_load` base branch first creates a base bundle and then reads
`model.weights_path`. It accepts the retained `{"state_dict": ...}` wrapper and a
plain state dictionary. Loading uses `strict=False` only to collect diagnostics;
any missing or unexpected key causes a `ValueError`, so base-model weights cannot be
silently omitted.

The legacy `irm_load` and `irm_deactivated` branches continue to read
`checkpoint["state_dict"]` with default strict loading. Their checkpoint
architecture, IRM target list, and flat model configuration must match the
constructed injected model. `irm_deactivated` changes runtime addition only after
loading; it does not remove IRM state.

There is no checkpoint conversion abstraction, IRM-only save/load path, or explicit
resume-training argument in the active entrypoint. Checkpoint modernization and a
future `CheckpointIO` boundary are deferred by the architecture-refactoring plan and
are not current behavior.
