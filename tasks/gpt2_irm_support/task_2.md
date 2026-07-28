# Task 2: Attach the IRM to GPT-2

## Context

GPT-2 uses pre-normalized decoder blocks under `model.transformer.h`. Its
post-attention residual reaches `ln_2` immediately before the MLP. The IRM must
compute and apply deltas at the same semantic residual-stream points used by the
Llama provider without placing GPT-2 paths in generic code.

## Prerequisites

- Tasks 0 and 1 are complete and approved.
- Read the injection and hook behavior in `docs/model_architecture.md`.
- Preserve `FeedForwardIRM` and `InjectionHandle` as model-independent contracts.

## Scope Boundaries

- Support standard causal `GPT2LMHeadModel` structure only.
- Do not copy or subclass Hugging Face GPT-2 model implementations.
- Do not add cross-attention support or change IRM network architecture.
- Checkpoint validation changes are deferred to Task 3.

## Detailed Description

Add `GPT2InjectionController` in its own file:

```python
class GPT2InjectionController:
    def __init__(self, injection_module):
        self.injection_module = injection_module
        self.source_residual = None
        self.hook_handles = []

    def reset_forward_state(self, module, arguments):
        self.source_residual = None
        self.injection_module.clear_cached_deltas()

    def remember_source_residual(self, module, arguments):
        self.source_residual = arguments[0]

    def compute_from_attention(
        self,
        module,
        arguments,
        output,
    ):
        if self.source_residual is None:
            raise RuntimeError(
                "GPT-2 source residual was not captured"
            )
        attention_output = (
            output[0] if isinstance(output, tuple) else output
        )
        self.injection_module.compute(
            self.source_residual + attention_output
        )

    def create_injection_hook(self, layer_index):
        def inject_before_mlp(module, arguments):
            hidden_states = arguments[0]
            return (
                self.injection_module.apply(
                    layer_index,
                    hidden_states,
                ),
                *arguments[1:],
            )
        return inject_before_mlp
```

Implement `GPT2Provider.attach_irm()`:

```python
decoder_layers = model.transformer.h
validate source and every target against len(decoder_layers)
reject an empty target list

injection_module = FeedForwardIRM(
    hidden_size=profile.hidden_size,
    target_layers=list(irm_spec.target_layers),
    size_modifier=irm_spec.size_modifier,
)
model.transformer.irm = injection_module

register model-level reset hook
register source block pre-hook to capture its residual
register source block attn post-hook to compute deltas
register each target block ln_2 pre-hook to apply its delta

return InjectionHandle(
    module=injection_module,
    detach_callback=controller.remove_hooks,
)
```

The registration must produce canonical keys beginning with
`transformer.irm.network.`. Hook removal must be idempotent.

## Expected Error Behavior

- Reject an empty target list.
- Reject source or target indices outside `[0, number_of_layers)`.
- Raise `RuntimeError("GPT-2 source residual was not captured")` if the attention
  hook executes without source capture.
- Let `FeedForwardIRM` raise when a target executes before the source or when
  tensor shapes do not match.
- Repeated `InjectionHandle.detach()` calls must not fail.

## Validation

- Build tiny local `GPT2LMHeadModel` objects with `GPT2Config`; use no network.
- Verify identical seeded base and IRM models produce exactly equal logits when
  the IRM is disabled.
- Verify `apply()` is called exactly for configured target layers.
- Verify the source layer may also be a target.
- Verify target-before-source execution cannot reuse previously cached deltas.
- Verify canonical `transformer.irm.network.*` state keys and no IRM state on a
  base model.
- Exercise `model.generate(..., use_cache=True)` to cover incremental generation.
- Verify idempotent hook detachment and every documented error.
- Run focused GPT-2 attachment tests and:

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

- Update model-architecture documentation.
- Inspect the unstaged diff and confirm it contains only this task.

## Acceptance Criteria

- IRM attachment is entirely owned by the GPT-2 provider/controller.
- The IRM computes from the source post-attention residual and injects before each
  target `ln_2`.
- Base bundles install neither IRM modules nor hooks.
- IRM bundles expose a functioning `InjectionHandle`.
- Disabled GPT-2 IRM behavior is exactly equivalent to the base model.
- Required documentation and the complete test suite are current and passing.
