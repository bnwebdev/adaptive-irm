# Adaptive IRM Context Signals

## Goal

Extend the IRM so an experiment can define `N` external context-signal neurons,
with every signal constrained to the inclusive range `[0, 1]`. Adaptive IRM
training and inference will condition the IRM on these signals alongside the
prompt hidden states. Setting `N` to zero, which is the default, must preserve
the existing IRM architecture, dataset schema, training batches, inference
usage, and checkpoint compatibility.

The signals are experiment-defined rather than domain-defined. One experiment
may use six positions for crisis severity (flood, hurricane, wildfire, and so
on), while another may assign entirely different meanings to the same number of
positions.

## Fixed Decisions

- `irm.signal_dimension` is a non-negative integer and defaults to `0`.
- A signal vector has exactly `signal_dimension` floating-point-compatible
  values, each in the inclusive range `[0, 1]`.
- Signal position semantics are determined by the experiment configuration.
  The model contains no crisis-specific names or behavior.
- For adaptive IRM computation, one signal vector is provided per prompt or
  dataset row. It is broadcast across that prompt's token positions and
  concatenated to the source hidden state immediately before the IRM's first
  linear layer:

  ```text
  source hidden state [batch, sequence, hidden_size]
    + context signal [batch, signal_dimension]
    -> broadcast signal [batch, sequence, signal_dimension]
    -> concatenate [batch, sequence, hidden_size + signal_dimension]
    -> existing IRM feed-forward network
    -> one hidden-size delta per target layer
  ```

- Conceptually, the ordinary and adaptive paths are:

  ```text
  ordinary:
  attention-derived IRM input
    -> hidden transformation -> activation -> hidden transformations
    -> target-layer deltas

  adaptive:
  [attention-derived IRM input, context signals]
    -> hidden transformation with signal-connected weights
    -> activation -> hidden transformations
    -> target-layer deltas
  ```

- The first linear layer has shape
  `[expanded_size, hidden_size + signal_dimension]`. Its final
  `signal_dimension` input columns are ordinary trainable IRM weights. The
  language-model loss must backpropagate through injected deltas into these
  signal-connected weights. Signal values are fixed inputs and are not trainable
  parameters themselves.

- The external signals condition only the IRM. They are not tokenized, added to
  the vocabulary, appended as text, or passed into the frozen base model's
  embeddings.
- `data.signal_columns` defines the ordered raw CSV columns used to build each
  signal vector. It defaults to an empty tuple and must contain exactly
  `irm.signal_dimension` unique names for adaptive training/data preparation.
- `data.signal_stratification.enabled` optionally requests deterministic,
  signal-aware train/validation/test splitting. It defaults to `false`,
  preserving the current random split. Enabling it is the complete user-facing
  configuration; numeric grouping and simultaneous-signal balancing remain
  internal implementation details.
- Prepared adaptive datasets contain `Index`, `Tokenized_Data`, and one
  `Context_Signals` vector column. With zero signals they continue to contain
  exactly `Index` and `Tokenized_Data`.
- Inference pairs each prompt with exactly one signal vector through a typed
  request boundary. Existing prompt-only configuration and command-line usage
  remain valid when `signal_dimension == 0`.
- Zero-signal `FeedForwardIRM` parameter shapes and state-dictionary keys remain
  identical to the current implementation, so existing ordinary IRM
  checkpoints remain loadable.
- Llama and GPT-2 use the same model-independent signal contract. Provider hooks
  continue to own only model-family-specific hidden-state capture and delta
  application.
- Missing, extra, non-numeric, non-finite, or out-of-range adaptive signals fail
  explicitly. Values are never silently clamped, padded, or truncated.
- Each task is implemented, validated, documented, and reviewed separately.

## Planned Interfaces

```python
@dataclass(frozen=True)
class IRMSpec:
    source_layer: int
    target_layers: tuple[int, ...]
    size_modifier: int = 3
    regularize_loss: bool = False
    checkpoint_path: Path | None = None
    signal_dimension: int = 0


@dataclass(frozen=True)
class SignalStratificationSpec:
    enabled: bool = False


@dataclass(frozen=True)
class DataSpec:
    directory: Path
    name: str
    batch_size: int = 8
    num_workers: int = 1
    signal_columns: tuple[str, ...] = ()
    signal_stratification: SignalStratificationSpec = (
        SignalStratificationSpec()
    )


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    context_signals: tuple[float, ...] = ()


class InjectionHandle:
    @contextmanager
    def use_context_signals(
        self,
        context_signals: torch.Tensor | None,
    ) -> Iterator[None]: ...
```

`FeedForwardIRM.compute()` continues to receive the captured source hidden
states. Signal values are not part of IRM construction and are not configured or
stored as lasting model state. Training may bind the complete `[batch_size,
signal_dimension]` matrix immediately before one language-model `forward()`;
inference may do the same for one `generate()` operation. A scoped handle remains
the planned cleanup mechanism, but correctness relies only on supplying the right
matrix before each controlled execution and using it in the IRM concatenation.

## Data Contract

For `signal_dimension: 6`, an experiment may declare:

```yaml
irm:
  source_layer: 0
  target_layers: [1]
  signal_dimension: 6

data:
  directory: datasets/crises
  name: crisis_prompts
  signal_columns:
    - flood
    - hurricane
    - wildfire
    - earthquake
    - drought
    - epidemic
  signal_stratification:
    enabled: true
```

The corresponding raw CSV contains `text` and the six configured columns. The
preparer keeps their configured order when producing `Context_Signals`. The
names are metadata for humans and data validation; only the ordered numeric
vector reaches the IRM.

When signal stratification is enabled, preparation derives internal labels from
the validated vectors so each split approximately preserves each signal's
presence and numeric-value distribution, as well as the proportions of rows with
no active signals, one active signal, or simultaneous active signals. These
derived labels are preparation metadata only; they are not saved as model inputs
or exposed as experiment configuration.

For zero signals, `signal_columns` is omitted or empty, the source CSV needs only
`text`, and prepared pickle frames keep the current two-column structure.

## Runtime Contract

Training adaptive batches contain:

```text
(input_ids, attention_mask, labels, context_signals)
```

Ordinary zero-signal batches remain:

```text
(input_ids, attention_mask, labels)
```

Each adaptive training/validation model call receives the batch signal tensor as
an input and runs inside `InjectionHandle.use_context_signals(...)`. Each
adaptive inference request likewise supplies its signal tensor to a scoped
generation operation. Hugging Face generation may issue multiple cached forwards
inside that operation, all of which see the request's signal. Exiting the scope
removes the binding, so a later request cannot reuse it; an absent required
signal produces an error.

Different rows in one training batch may carry different signal vectors. Binding
the complete matrix once does not make the signal global across those rows: the
IRM broadcasts row `i` only across row `i`'s token positions. Training and
inference do not require overlapping calls with different signal matrices on one
model instance.

Base inference ignores no supplied adaptive data: the request/configuration
boundary rejects non-empty signals for a base-only run. Compare mode uses the
same prompt for both branches, supplies the signal only to the IRM branch, and
keeps all text-generation arguments identical.

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Define adaptive signal configuration | Add validated, typed signal dimension, dataset column, and inference request contracts while preserving zero-signal defaults. |
| 1 | Condition the IRM on context signals | Extend the model-independent injection module and handle, with unchanged zero-signal parameter shapes and provider behavior. |
| 2 | Prepare adaptive datasets | Read, validate, split, tokenize, and save ordered row-level signals without changing zero-signal prepared data. |
| 3 | Train with adaptive signal batches | Load and collate signal vectors and supply them as scoped inputs to training and validation forwards. |
| 4 | Run adaptive inference end to end | Pair prompts with signals in configuration/CLI, wire generation and comparison, add examples, and complete integration documentation. |

## Completion Criteria

- Configuration accepts any non-negative signal dimension and rejects malformed
  dimensions, signal-column declarations, and inference vectors.
- With `signal_dimension == 0`, the IRM's architecture and state dictionary are
  byte-shape compatible with the current ordinary IRM contract.
- With `signal_dimension > 0`, changing only the signal vector can change the
  IRM deltas for identical source hidden states.
- Backpropagation produces gradients for the first layer's signal-connected
  weight columns, an optimizer step updates those columns, and frozen base-model
  parameters remain unchanged.
- Adaptive source data is validated before prepared files are written, and
  prepared rows preserve prompt/signal association through splitting.
- Optional signal-aware splitting supports one-hot, all-zero, intermediate, and
  simultaneous signal vectors without requiring users to configure numeric
  boundaries.
- Training supplies the correct row-level vectors to both training and
  validation forwards on the model device.
- Inference supplies one vector per prompt, preserves it across cached generation
  forwards, and never leaks a previous prompt's vector.
- Llama and GPT-2 attachment regressions, checkpoint regressions, data tests,
  training tests, inference tests, and the complete test suite pass.
- Architecture, configuration, data, training, inference, and checkpoint
  documentation describe the implemented behavior.

## Task Files

- [Task 0](../tasks/adaptive_irm_context_signals/task_0.md)
- [Task 1](../tasks/adaptive_irm_context_signals/task_1.md)
- [Task 2](../tasks/adaptive_irm_context_signals/task_2.md)
- [Task 3](../tasks/adaptive_irm_context_signals/task_3.md)
- [Task 4](../tasks/adaptive_irm_context_signals/task_4.md)
