# Model Architecture

## Legacy Copied Implementations

`src/llama_models/llama_model.py` and
`src/llama_models/llama_for_causal.py` are local copies of the Hugging Face Llama
decoder and causal language-model implementation. The base causal model subclasses
`LlamaPreTrainedModel` and contains the copied `LlamaModel` plus an `lm_head`.

These copied implementations remain in the repository for compatibility but are no
longer constructed by production setup, training, or inference. The legacy injected
branch consists of:

- `InjectedLlamaModel` in `src/llama_models/injected_llama_model.py`, which creates
  one shared `FeedForwardIRM` and passes that same module to every decoder layer;
- `InjectedLlamaDecoderLayer`, a copied decoder layer that calls the IRM after the
  attention residual and adds a selected delta before the layer MLP; and
- `LlamaForCausalLM` in `src/llama_models/injected_llama_for_causal.py`, which
  combines Hugging Face `LlamaPreTrainedModel` behavior with PyTorch Lightning
  training hooks in the same class.

The legacy injected causal model builds `transformers.LlamaConfig` from the unrestricted
experiment configuration's `model_config`, creates `InjectedLlamaModel`, and creates
an untied linear `lm_head`. Its forward method computes ordinary shifted-token
cross-entropy. When `regularize_loss` is true, it adds
`(1e-4 / number_of_target_layers) * sum(abs(irm.weights))`.
Factory-backed training uses the Hugging Face causal-model loss through
`CausalLMTrainingTask`; the legacy `regularize_loss` addition is not active on that
path.

## Llama Profile Resolution

`src/model_profiles/` now isolates provider-owned Llama identity and architecture
facts from experiment choices. `LlamaProfileResolver` reads
`configs/model_profiles/llama.yaml` and returns an immutable
`ResolvedModelProfile` containing:

- provider and profile names;
- Hugging Face model and tokenizer identifiers; and
- architecture overrides for model construction.

The resolved profile exposes `hidden_size`, `number_of_hidden_layers`, and
`maximum_sequence_length` as named properties. The checked-in 7B and 13B chat
profiles retain the corresponding values from `get_HF_config()`, including the
existing 128-token maximum sequence length.

An unknown name raises `UnknownModelProfileError` and lists the available profile
names. `get_HF_config()` and legacy `model_config` remain only for inactive or
standalone legacy utilities.

## Provider and Factory Boundary

`src/model_factory/` provides the production model-independent construction
boundary. `ModelFactory` accepts only a `ModelSpec`, a
`ModelVariant`, and an optional `IRMSpec`; training, data, inference, runtime, and
output configuration do not enter this boundary.

The factory resolves the selected provider through `ModelRegistry`. Registration
rejects duplicate names with `DuplicateProviderError`, while lookup rejects unknown
names with `UnknownProviderError` and reports the sorted available names. The shared
`create_model_factory()` composition function registers the Llama provider
against the checked-in Llama profile resolver. Every production model entrypoint
uses this composition root rather than constructing providers directly.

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

`ModelFactory.create_tokenizer()` resolves and creates only a tokenizer. Base bundle
creation returns a `ModelBundle` containing the model, tokenizer, resolved profile,
and `ModelVariant.BASE`. IRM bundle creation requires a non-null `IRMSpec`, creates
the same Hugging Face base model, delegates attachment to the selected provider, and
returns `ModelVariant.IRM` with a non-null `InjectionHandle`.

Setup, training, and all production inference modes use this boundary. Setup saves
the factory model's state dictionary. Base and IRM inference consume the model and
tokenizer from their respective bundles, and comparison passes both bundles through
the model-independent `InferenceRunner`. Training wraps an IRM bundle in
`CausalLMTrainingTask`. Task 9's temporary missing-data compatibility path also uses
the tokenizer from that bundle; standalone explicit data preparation remains legacy
until Task 10.

## Model-Independent Injection Contract

`src/injection/` now owns the model-independent injection boundary.
`InjectionModule` defines computation, layer application, activation, and tensor
diagnostics. `InjectionHandle` is the supported external API: it exposes only the
injection parameters, enables or disables application, returns diagnostics, and can
invoke an optional detach callback. The legacy causal model exposes its handle
through `get_injection_handle()`. Production training receives the provider-created
handle on `ModelBundle`; external callers do not need to know the internal
`model.irm` path.

`FeedForwardIRM` implements this contract. It receives explicit hidden-size and
target-layer values and contains no configuration, environment, device-selection,
or logging logic. Because it is registered beneath the language model, ordinary
`model.to(device)` calls move its parameters. With the default `size_modifier=3`,
its feed-forward network is:

```text
hidden_size
  -> Linear(hidden_size, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * number_of_target_layers)
```

The legacy injected Llama still runs the IRM on hidden states after layer 0
self-attention has been added to its residual. `compute()` stores, rather than
returns, its reshaped output:

```python
raw_output = irm_network(source_hidden_states)
layer_deltas = raw_output.view(
    batch_size,
    sequence_length,
    hidden_size,
    number_of_target_layers,
)
```

For each decoder layer whose index occurs in `IRM_layers`, `apply()` selects the
matching final-dimension slice and adds it to that layer's post-attention residual.
The layer then applies post-attention normalization, the Llama MLP, and the MLP
residual as usual. Applying an enabled IRM before `compute()`, selecting a
non-target layer, or applying a mismatched tensor shape raises a specific runtime
error. A disabled IRM returns the exact input tensor unchanged.

```text
layer 0 attention output + residual
  -> shared IRM feed-forward network
  -> reshape into one delta per configured target layer
  -> at each configured layer, add its delta after the attention residual
  -> continue into that target layer's post-attention norm and MLP
```

Layer 0 can both produce the IRM output and receive its own selected delta. The source
layer remains fixed at layer 0 in the legacy implementation and is selected by
`IRMSpec.source_layer` in the provider path.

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

## Activation and Logging

Injection is enabled by default. `InjectionHandle.disable()` preserves computation
and the latest diagnostic deltas but makes target-layer application return the
unmodified hidden states; `enable()` restores delta addition.

`FeedForwardIRM.diagnostics()` returns its latest delta tensor without converting,
writing, or visualizing it. Its cached deltas are cleared at the start of every
provider-path model forward so a failed or out-of-order hook cannot reuse values from
a previous request. For the inactive legacy path, `LegacyTensorReporter`
receives those diagnostics and preserves the existing per-token CSV and prompt
heatmap workflow when `do_logging` is true. The reporter writes below
`{default_root_dir}/results/{experiment_name}/`; the neural module itself has no
filesystem or plotting dependency.
