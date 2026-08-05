# Model Architecture

## Hugging Face Model Implementation

The repository uses `AutoModelForCausalLM` as the language-model implementation.
It does not contain copied Llama decoder or causal-model classes. Provider-owned
hooks add IRM behavior without combining the Hugging Face model and PyTorch
Lightning training code.

`CausalLMTrainingTask` uses the Hugging Face causal-model loss. Although
`IRMSpec.regularize_loss` remains in the validated configuration for compatibility,
no additional legacy L1 term is applied.

## Model Profile Resolution

`src/model_profiles/` isolates provider-owned model identity and architecture
facts from experiment choices. `LlamaProfileResolver` reads
`configs/model_profiles/llama.yaml`, while `GPT2ProfileResolver` reads
`configs/model_profiles/gpt2.yaml`. Each returns an immutable
`ResolvedModelProfile` containing:

- provider and profile names;
- Hugging Face model and tokenizer identifiers; and
- architecture overrides for model construction.

The resolved profile exposes `hidden_size`, `number_of_hidden_layers`, and
`maximum_sequence_length` as named properties. The checked-in Llama 7B and 13B
chat profiles retain the architecture values used by the project, including the
existing 128-token maximum sequence length. The `gpt2_base` profile identifies
`openai-community/gpt2` and preserves its pretrained architecture: hidden size
768, 12 hidden layers, 12 attention heads, 1024 maximum positions, and a
50,257-token vocabulary.

An unknown name raises `UnknownModelProfileError`, identifies the selected model
family, and lists that provider's available profile names. Experiment configuration
does not carry a model architecture dictionary.

## Provider and Factory Boundary

`src/model_factory/` provides the production model-independent construction
boundary. `ModelFactory` accepts only a `ModelSpec`, a
`ModelVariant`, and an optional `IRMSpec`; training, data, inference, runtime, and
output configuration do not enter this boundary.

The factory resolves the selected provider through `ModelRegistry`. Registration
rejects duplicate names with `DuplicateProviderError`, while lookup rejects unknown
names with `UnknownProviderError` and reports the sorted available names. The shared
`create_model_factory()` composition function registers the Llama and GPT-2
providers against their checked-in profile resolvers. Every production model
entrypoint uses this composition root rather than constructing providers directly.

`LlamaProvider` owns the Llama-specific Hugging Face construction:

- profile resolution delegates to `LlamaProfileResolver`;
- tokenizer construction uses the profile tokenizer identifier, explicitly selects
  the slow tokenizer to preserve the current `LlamaTokenizer` approach, and assigns
  EOS as padding only when no padding token exists;
- base-model construction loads `AutoConfig`, applies the profile architecture
  overrides, and passes that configuration to `AutoModelForCausalLM`; and
- IRM attachment validates the configured source and target layer indices, registers
  one `FeedForwardIRM` at `model.model.irm`, and installs Llama-specific forward
  hooks; and
- Hugging Face authentication is read from `HF_TOKEN`, with an absent value passed
  as `None` so the Hugging Face saved login state remains available.

`GPT2Provider` owns GPT-2 base construction through the same provider contract:

- profile resolution delegates to `GPT2ProfileResolver`;
- tokenizer construction selects the fast Hugging Face tokenizer and assigns EOS
  as padding only when no padding token exists;
- a tokenizer with neither padding nor a usable EOS identifier is rejected instead
  of leaving padding undefined;
- base-model construction loads `AutoConfig`, applies the checked-in GPT-2
  architecture overrides, and passes it to `AutoModelForCausalLM`; and
- IRM attachment validates the configured source and target layer indices,
  registers one `FeedForwardIRM` at `model.transformer.irm`, and installs
  GPT-2-specific forward hooks; and
- authentication follows the same optional `HF_TOKEN` behavior as Llama.

GPT-2 internal layer paths remain inside `GPT2Provider` and
`GPT2InjectionController`; the generic factory and injection contracts do not
refer to `model.transformer.h`, `attn`, or `ln_2`.

`ModelFactory.create_tokenizer()` resolves and creates only a tokenizer. Base bundle
creation returns a `ModelBundle` containing the model, tokenizer, resolved profile,
effective maximum sequence length, and `ModelVariant.BASE`. The effective length
defaults to the profile's maximum position count and may be reduced by the
experiment without modifying architecture overrides. IRM bundle creation requires
a non-null `IRMSpec`, creates the same Hugging Face base model, delegates attachment
to the selected provider, and returns `ModelVariant.IRM` with a non-null
`InjectionHandle`.

Setup, training, and all production inference modes use this boundary. Setup saves
the factory model's state dictionary. Base and IRM inference consume the model and
tokenizer from their respective bundles, and comparison passes both bundles through
the model-independent `InferenceRunner`. Training wraps an IRM bundle in
`CausalLMTrainingTask`. Explicit data preparation calls
`ModelFactory.create_tokenizer()` and does not instantiate a language model.
None of these orchestration components branches on `llama` or `gpt2`.

## Model-Independent Injection Contract

`src/injection/` now owns the model-independent injection boundary.
`InjectionModule` defines computation, layer application, activation, and
diagnostics. `InjectionHandle` is the supported external API: it exposes only the
injection parameters, enables or disables application, scopes context signals,
returns diagnostics, and can invoke an optional detach callback. Production
training receives the provider-created handle on `ModelBundle`; external callers
do not need to know the internal `model.irm` path.

`FeedForwardIRM` implements this contract. It receives explicit hidden-size and
target-layer values plus the validated signal dimension and contains no experiment
configuration, environment, device-selection, or logging logic. Both providers
pass `IRMSpec.signal_dimension` during attachment. Because the module is registered
beneath the language model, ordinary `model.to(device)` calls move its parameters.
With the default `size_modifier=3`, its feed-forward network is:

```text
[hidden_size, signal_dimension]
  -> Linear(hidden_size + signal_dimension, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * number_of_target_layers)
```

For a zero signal dimension, the first layer remains exactly
`Linear(hidden_size, hidden_size * 3)`, including its state-dictionary keys and
parameter shapes. For a positive dimension, the final columns of the first linear
weight are ordinary trainable IRM parameters connected to the context signals.
They are returned by `InjectionHandle.parameters()` with the rest of the IRM and
do not form a separate embedding, buffer, loss, or optimizer group.

Adaptive callers bind one complete `[batch_size, signal_dimension]` tensor around
one controlled model operation:

```python
with model_bundle.injection.use_context_signals(context_signals):
    output = model_bundle.model(...)
```

`compute()` validates rank, batch size, dimension, finite values, and the inclusive
`[0, 1]` range. It moves the values to the hidden-state device and dtype, broadcasts
each row across the sequence dimension, concatenates them after the attention-derived
hidden values, and runs the existing network. A positive-dimension IRM refuses to
compute without an active scope. Scope exit clears the binding even after an
exception, and nested scopes restore the outer binding. The bound tensor is transient:
it is not a parameter, buffer, or checkpoint entry. Diagnostics expose it only while
its scope is active. This sequential scope does not promise concurrent calls on the
same injection instance.

Training opens this scope around each training and validation model forward.
Inference opens it around the complete `model.generate()` operation, so the same
request vector remains bound across cached incremental forwards and is cleared
before the next sequential request. Base inference has no injection scope, while
comparison derives an empty-signal request for its base branch and preserves the
original adaptive request for its IRM branch.

The Llama provider runs the IRM on hidden states after the configured source
layer's self-attention has been added to its residual. `compute()` stores, rather
than returns, its reshaped output:

```python
network_input = source_hidden_states
if signal_dimension > 0:
    expanded_signals = context_signals.unsqueeze(1).expand(
        batch_size,
        sequence_length,
        signal_dimension,
    )
    network_input = torch.cat(
        (source_hidden_states, expanded_signals),
        dim=-1,
    )
raw_output = irm_network(network_input)
layer_deltas = raw_output.view(
    batch_size,
    sequence_length,
    hidden_size,
    number_of_target_layers,
)
```

For each decoder layer whose index occurs in `IRM_layers`, `apply_delta()`
selects the matching final-dimension slice and adds it to that layer's
post-attention residual. The layer then applies post-attention normalization,
the Llama MLP, and the MLP residual as usual. Applying an enabled IRM before
`compute()`, selecting a
non-target layer, or applying a mismatched tensor shape raises a specific runtime
error. A disabled IRM returns the exact input tensor unchanged.

```text
layer 0 attention output + residual
  -> shared IRM feed-forward network
  -> reshape into one delta per configured target layer
  -> at each configured layer, add its delta after the attention residual
  -> continue into that target layer's post-attention norm and MLP
```

The source layer can both produce the IRM output and receive its own selected delta.
It is selected by `IRMSpec.source_layer`.

## Llama Hook Attachment

`LlamaInjectionController` contains all transient forward state and hook handles for
the provider path. The generic factory and injection contracts do not refer to
`model.model.layers`, `self_attn`, or `post_attention_layernorm`.

Attachment performs these steps:

```text
validate source and target indices against model.model.layers
  -> register FeedForwardIRM at model.model.irm
  -> reset cached residual and deltas before each causal-model forward
  -> capture the source decoder block input
  -> observe the source self-attention output
  -> compute deltas from source residual + attention output
  -> apply each selected delta before its target post-attention normalization
```

An empty target list or an index outside `[0, number_of_layers)` raises `ValueError`.
The controller raises `RuntimeError` if the attention hook runs without source
residual capture, while `FeedForwardIRM` raises if a target hook attempts application
before delta computation. Calling `InjectionHandle.detach()` removes every installed
hook; repeated detachment is safe.

Base bundles do not create `model.model.irm` or install these hooks. Disabling an IRM
bundle through its handle preserves delta computation and diagnostics but returns the
exact target hidden-state tensors unchanged. With identical model weights and
evaluation settings, its logits therefore match those from a base bundle.

## GPT-2 Hook Attachment

`GPT2InjectionController` gives GPT-2 the same model-independent injection
contract while using the residual points exposed by Hugging Face GPT-2 blocks.
Attachment performs these steps:

```text
validate source and target indices against model.transformer.h
  -> register FeedForwardIRM at model.transformer.irm
  -> reset cached residual and deltas before each causal-model forward
  -> capture the source GPT2Block input residual
  -> observe the source attention output
  -> compute deltas from source residual + attention output
  -> apply each selected delta before its target ln_2
```

The source layer may also be a target because its attention hook computes deltas
before that block reaches `ln_2`. A target earlier than the source raises before
using stale state: the model-level pre-hook clears the previous forward's cached
deltas first. This reset also applies to every incremental forward issued by
`generate(..., use_cache=True)`.

An empty target list or an index outside `[0, number_of_layers)` raises
`ValueError`. The controller raises
`RuntimeError("GPT-2 source residual was not captured")` if its attention hook
runs without the source block pre-hook. Hook detachment is idempotent.

GPT-2 base bundles do not create `model.transformer.irm` or install hooks.
Disabling an attached GPT-2 IRM preserves delta computation but returns each
target residual unchanged, producing logits exactly equal to an identically
initialized base model in evaluation mode. Newly attached state uses canonical
keys beginning with `transformer.irm.network.`.

Checkpoint loading remains model-independent: it locates the injection handle's
module by identity among the language model's registered modules and derives
`transformer.irm.` from that location. The same mechanism derives `model.irm.`
for Llama. Generic checkpoint code therefore does not branch on provider names
or depend on either provider's decoder-layer layout.

## Activation and Logging

Injection is enabled by default. `InjectionHandle.disable()` preserves computation
and the latest diagnostic deltas but makes target-layer application return the
unmodified hidden states; `enable()` restores delta addition.

For every enabled target-layer application, `FeedForwardIRM` measures the aggregate
vector norm of the detached delta, the aggregate vector norm of the detached target
hidden states before addition, and their ratio. A fixed epsilon protects the ratio
when the hidden-state norm is zero. The measurements are observation-only scalar
floats: they do not retain computation graphs or change the applied delta, output
tensor, gradient path, device, or dtype.

`FeedForwardIRM.diagnostics()` continues returning its latest delta tensor and also
returns `latest_layer_diagnostics`, keyed by every configured target-layer index.
An unapplied target is represented by `None`; an applied target contains
`delta_norm`, `hidden_state_norm`, and `delta_to_hidden_ratio`. The nested diagnostic
maps are defensive copies, so callers cannot mutate the module's state.

Cached deltas and per-layer measurements are cleared together at the start of every
provider-path model forward. This prevents a failed, disabled, or out-of-order hook
and a later generation request from reporting values from an earlier forward.
Diagnostics do not accumulate history and the injection module has no filesystem or
plotting dependency.
