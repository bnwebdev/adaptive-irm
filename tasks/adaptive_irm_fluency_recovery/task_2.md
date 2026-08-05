# Task 2: Add IRM Delta Magnitude Diagnostics

## Context

Current diagnostics expose raw latest deltas but do not quantify their size
relative to target hidden states. Before changing injection behavior, experiments
need comparable per-layer evidence showing whether IRM deltas overwhelm GPT-2
representations.

## Prerequisites and Scope Boundaries

- Tasks 0 and 1 must be done and this task explicitly approved.
- Read `docs/model_architecture.md`, `docs/inference_pipeline.md`, and
  `docs/adaptive_irm_experiment_improvement_proposal.md`.
- Add observation only; do not scale, clamp, normalize, or regularize deltas.
- Preserve existing `InjectionHandle` boundary and provider independence.
- Define each reusable diagnostic calculation in its own utility file.

## Detailed Implementation Description

Capture detached aggregate norms when a delta is applied. Report each configured
target layer independently. Avoid retaining full computation graphs or growing
history across requests.

```python
delta_norm = vector_norm(layer_delta.detach())
hidden_norm = vector_norm(hidden_states.detach())
ratio = delta_norm / max(hidden_norm, epsilon)

latest_layer_diagnostics[layer_index] = {
    "delta_norm": delta_norm,
    "hidden_state_norm": hidden_norm,
    "delta_to_hidden_ratio": ratio,
}
```

Clear per-forward state with existing cached-delta reset. Expose immutable or
defensive diagnostic values through the injection handle. Add concise inference
reporting suitable for fixed comparison runs.

## Expected Error Behavior

- Zero hidden norm must not divide by zero or return NaN.
- Missing application for a target layer must be represented explicitly, not as
  a fabricated zero.
- Diagnostics must not change model outputs, gradients, devices, or dtypes.
- Existing out-of-order injection errors remain unchanged.

## Validation Steps and Acceptance Criteria

1. Test exact diagnostic values on controlled tensors.
2. Test finite zero-hidden behavior.
3. Test reset between forwards and generation requests.
4. Prove enabled output matches pre-task behavior numerically.
5. Run injection, GPT-2 attachment, inference, and training tests.
6. Update model architecture and inference docs.
7. Inspect diff; confirm no steering behavior changed.

Accepted only when each applied layer reports reliable finite ratios and changes
remain unstaged.
