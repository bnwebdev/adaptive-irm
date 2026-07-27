# Checkpoints

## Base Checkpoint

`src/setup.py` downloads the tokenizer and copied base
`llama_models.llama_for_causal.LlamaForCausalLM` from Hugging Face. It writes:

```python
torch.save(
    {"state_dict": model.state_dict()},
    "../default_checkpoints/Llama-2-7b-chat-hf.ckpt",
)
```

The exact directory and name are function parameters. This is a plain PyTorch
dictionary containing a single `state_dict` entry; it is not a complete Lightning
training checkpoint.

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
model.irm.basic_forward.
```

The sequential network's parameterized layers are indices `0`, `2`, `4`, `6`, and
`8`, each with `weight` and `bias`. Because the same IRM module is also registered
on every `InjectedLlamaDecoderLayer`, a state dictionary can additionally expose
aliased paths beginning `model.layers.<layer>.irm.basic_forward.`. Consumers should
not infer an IRM-only file format from either prefix; current checkpoints contain
the full model.

## Loading During Inference

The `static_load`, `irm_load`, and `irm_deactivated` inference branches all read
`checkpoint["state_dict"]` with default strict loading. The checkpoint architecture,
IRM target list, and model configuration must therefore match the model constructed
from YAML. `irm_deactivated` changes runtime addition only after loading; it does not
remove IRM state.

There is no checkpoint conversion abstraction, IRM-only save/load path, or explicit
resume-training argument in the active entrypoint. Checkpoint modernization and a
future `CheckpointIO` boundary are deferred by the architecture-refactoring plan and
are not current behavior.
