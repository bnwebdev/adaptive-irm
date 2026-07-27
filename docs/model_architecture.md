# Model Architecture

## Base and Injected Implementations

`src/llama_models/llama_model.py` and
`src/llama_models/llama_for_causal.py` are local copies of the Hugging Face Llama
decoder and causal language-model implementation. The base causal model subclasses
`LlamaPreTrainedModel` and contains the copied `LlamaModel` plus an `lm_head`.

The injected branch consists of:

- `InjectedLlamaModel` in `src/llama_models/injected_llama_model.py`, which creates
  one shared `IRM` and passes that same module to every decoder layer;
- `InjectedLlamaDecoderLayer`, a copied decoder layer that calls the IRM after the
  attention residual and adds a selected delta before the layer MLP; and
- `LlamaForCausalLM` in `src/llama_models/injected_llama_for_causal.py`, which
  combines Hugging Face `LlamaPreTrainedModel` behavior with PyTorch Lightning
  training hooks in the same class.

The injected causal model builds `transformers.LlamaConfig` from the unrestricted
experiment configuration's `model_config`, creates `InjectedLlamaModel`, and creates
an untied linear `lm_head`. Its forward method computes ordinary shifted-token
cross-entropy. When `regularize_loss` is true, it adds
`(1e-4 / number_of_target_layers) * sum(abs(irm.weights))`.

## Additive Llama Profile Resolution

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
names. `get_HF_config()`, the legacy `model_config`, and all current
model-construction entrypoints remain unchanged.

## Additive Provider and Factory Boundary

`src/model_factory/` now provides the model-independent construction boundary for
later runtime migration. `ModelFactory` accepts only a `ModelSpec`, a
`ModelVariant`, and an optional `IRMSpec`; training, data, inference, runtime, and
output configuration do not enter this boundary.

The factory resolves the selected provider through `ModelRegistry`. Registration
rejects duplicate names with `DuplicateProviderError`, while lookup rejects unknown
names with `UnknownProviderError` and reports the sorted available names. The shared
`create_model_factory()` composition function registers the Llama provider
against the checked-in Llama profile resolver. Future entrypoints can therefore use
the same composition root rather than constructing providers directly.

`LlamaProvider` owns the Llama-specific Hugging Face construction:

- profile resolution delegates to `LlamaProfileResolver`;
- tokenizer construction uses the profile tokenizer identifier, explicitly selects
  the slow tokenizer to preserve the current `LlamaTokenizer` approach, and assigns
  EOS as padding only when no padding token exists;
- base-model construction loads `AutoConfig`, applies the profile architecture
  overrides, and passes that configuration to `AutoModelForCausalLM`; and
- Hugging Face authentication is read from `HF_TOKEN`, with an absent value passed
  as `None` so the Hugging Face saved login state remains available.

`ModelFactory.create_tokenizer()` resolves and creates only a tokenizer. Base bundle
creation returns a `ModelBundle` containing the model, tokenizer, resolved profile,
and `ModelVariant.BASE`. IRM construction and `InjectionHandle` remain deliberate
temporary boundaries: IRM bundle requests and Llama attachment raise clear
`NotImplementedError` messages until the later IRM tasks implement them.

Setup and the two base inference branches now use this boundary. Setup saves the
factory model's state dictionary, while base inference consumes both the model and
tokenizer from a base bundle. IRM inference, training, and data preparation still use
their legacy direct construction paths.

## IRM Network

`src/llama_models/irm.py:IRM` reads the hidden size and target layer list from the
shared configuration. With the default `size_modifier=3`, its feed-forward network
is:

```text
hidden_size
  -> Linear(hidden_size, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * 3) -> ReLU
  -> Linear(hidden_size * 3, hidden_size * number_of_target_layers)
```

The IRM runs on the hidden states after layer 0 self-attention has been added to its
residual. It stores, rather than returns, its reshaped output:

```python
raw_output = irm_network(source_hidden_states)
layer_deltas = raw_output.view(
    batch_size,
    sequence_length,
    hidden_size,
    number_of_target_layers,
)
```

For each decoder layer whose index occurs in `IRM_layers`,
`get_layer_weights(layer_index)` selects the matching final-dimension slice and
`injected_operation` adds it to that layer's post-attention residual. The layer then
applies post-attention normalization, the Llama MLP, and the MLP residual as usual.

```text
layer 0 attention output + residual
  -> shared IRM feed-forward network
  -> reshape into one delta per configured target layer
  -> at each configured layer, add its delta after the attention residual
  -> continue into that target layer's post-attention norm and MLP
```

Layer 0 can both produce the IRM output and receive its own selected delta. The source
layer is not configurable in the current implementation.

## Activation and Logging

`IRM.active_irm` defaults to true. `deactivate()` preserves IRM computation and
stored weights but makes `injected_operation` return the unmodified language-model
hidden states; `activate()` restores addition.

When `do_logging` is true, `IRM` creates `utils.tensor_logger.tensor_logger`.
Every IRM forward writes per-token, per-layer delta values to CSV. Calling
`LlamaForCausalLM.log_irm()` delegates through `InjectedLlamaModel.log_irm()` to
`IRM.logModel()`, which advances prompt state and generates heatmaps from those CSVs.
The logger writes below
`{default_root_dir}/results/{experiment_name}/`.
