# Task 1: Condition the IRM on Context Signals

## Context

The existing `FeedForwardIRM` maps source-layer hidden states directly into one
delta per target layer. Adaptive IRM must additionally consume an experiment's
external signal vector. This task implements that computation behind the public
injection boundary without yet wiring datasets or inference entrypoints.

## Prerequisites

- Task 0 is complete and approved.
- Read `docs/model_architecture.md` and `docs/checkpoints.md`.
- Use the validated `IRMSpec.signal_dimension`; do not introduce another source
  of truth.

## Scope Boundaries

- Extend `InjectionModule`, `InjectionHandle`, and `FeedForwardIRM` for context
  signals.
- Pass the configured dimension through both provider attachment paths.
- Preserve existing hook positions and target-delta behavior.
- Add focused unit/provider/checkpoint regressions.
- Do not change prepared datasets, Lightning batches, training steps, or
  inference generation in this task.

## Detailed Implementation Description

Add a model-independent context-manager method through `InjectionHandle`:

```python
with injection.use_context_signals(context_signals):
    output = language_model(...)
```

`InjectionModule` owns the internal bind/unbind operations used by this scope.
`FeedForwardIRM` may hold the currently scoped tensor only for the lifetime of
the operation; signal values must not become constructor configuration,
parameters, buffers, checkpoint state, or persistent context between calls.

Construct the first IRM linear layer with input width:

```python
network_input_size = hidden_size + signal_dimension
```

All later layers and output shapes remain unchanged. With a zero dimension this
must instantiate precisely the same `nn.Sequential` shapes and state-dictionary
keys as the current implementation.

Treat the added first-layer columns as the adaptive signal-neuron weights:

```text
first_linear.weight[:, :hidden_size]
    -> weights for the attention-derived hidden input

first_linear.weight[:, hidden_size:]
    -> weights for the configured context signals
```

They are normal IRM parameters exposed by `InjectionHandle.parameters()` and
must remain in the IRM-only optimizer. Do not introduce separate signal
parameters, embeddings, losses, or an optimizer group.

At compute time:

```python
if signal_dimension == 0:
    network_input = source_hidden_states
else:
    validate scoped signals have shape [batch_size, signal_dimension]
    signals = signals.to(
        device=source_hidden_states.device,
        dtype=source_hidden_states.dtype,
    )
    expanded = signals.unsqueeze(1).expand(
        batch_size,
        sequence_length,
        signal_dimension,
    )
    network_input = torch.cat(
        (source_hidden_states, expanded),
        dim=-1,
    )
network_output = self.network(network_input)
```

Validate the tensor rank, batch dimension, configured signal dimension, finite
values, and `[0, 1]` range. A nonzero adaptive IRM must refuse to compute outside
a signal scope. The context manager must restore the prior binding on nested
scope exit and clear the binding in a `finally` path on normal or exceptional
exit. Diagnostics may expose signals only while their operation is active; after
exit they must not retain the supplied values.

This scope is a delivery and cleanup mechanism, not a concurrency abstraction.
The supported execution contract binds one complete signal matrix before one
controlled model call. Rows inside that matrix may contain different vectors.

Both `LlamaProvider` and `GPT2Provider` pass `IRMSpec.signal_dimension` to
`FeedForwardIRM`. Their hook controllers continue calling `compute(hidden_states)`
at the same residual point; they must not learn about signal semantics.

## Expected Error Behavior

- A positive-dimension IRM raises before network computation when no scoped
  signal was supplied for the current operation.
- Reject rank other than two, wrong batch size, wrong final dimension,
  non-finite values, and values outside `[0, 1]`.
- Zero-signal IRM rejects non-empty signal tensors instead of ignoring them.
- Error messages report expected and actual shapes or the invalid value class.
- Preserve the existing errors for stale deltas, non-target layers, and shape
  mismatches.

## Validation

- Add direct `FeedForwardIRM` tests proving:
  - zero-signal architecture/state shapes match the former implementation;
  - adaptive network input width is `hidden_size + signal_dimension`;
  - the last first-layer input columns correspond to signal values;
  - a signal vector is broadcast over sequence positions;
  - identical hidden states with different signals can produce different deltas;
  - a backward pass produces nonzero gradients in signal-connected first-layer
    columns for a non-degenerate test batch;
  - every invalid tensor case raises before delta application;
  - normal and exceptional scope exit remove the supplied values;
  - nested scopes restore the outer operation's values.
- Extend Llama and GPT-2 attachment tests for dimension propagation and adaptive
  forward behavior.
- Extend checkpoint tests to prove an existing zero-signal checkpoint loads and
  a mismatched adaptive dimension fails with a clear shape incompatibility.
- Run:

```bash
PYTHONPATH=src python -m unittest \
  tests.test_injection_handle \
  tests.test_llama_irm_attachment \
  tests.test_gpt2_irm_attachment \
  tests.test_checkpoint_io

PYTHONPATH=src python -m unittest discover -s tests
```

- Update `docs/model_architecture.md` and `docs/checkpoints.md`.
- Inspect the unstaged diff and confirm it contains only Task 1 scope.

## Acceptance Criteria

- The IRM can condition its deltas on an arbitrary configured signal dimension.
- Context enters only the IRM network and is broadcast consistently across each
  prompt's token positions.
- Signal-connected first-layer weights participate in ordinary autograd and are
  exposed through the existing injection parameter boundary.
- Zero-signal modules retain current parameter shapes, keys, outputs, and
  checkpoint compatibility.
- Both supported providers implement the same public adaptive injection contract.
