# Task 6: Implement Llama Provider IRM Attachment

## Context

Replace the copied injected-Llama forward path with hooks attached to a normal Hugging Face Llama model. All knowledge of Llama’s internal layer names must stay inside the Llama provider package.

The hook order must preserve current IRM semantics.

## Prerequisites

- Tasks 0–5 are complete and approved.
- Read current IRM and decoder-layer behavior in `docs/model_architecture.md`.

## Detailed Description

Create `LlamaInjectionController` in its own file. It owns transient forward state and hook handles:

```python
class LlamaInjectionController:
    def __init__(self, injection_module: FeedForwardIRM):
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
                "Llama source residual was not captured"
            )

        attention_output = (
            output[0] if isinstance(output, tuple) else output
        )
        post_attention_hidden_states = (
            self.source_residual + attention_output
        )
        self.injection_module.compute(
            post_attention_hidden_states
        )

    def create_injection_hook(self, layer_index):
        def inject_before_mlp(module, arguments):
            hidden_states = arguments[0]
            injected_hidden_states = (
                self.injection_module.apply(
                    layer_index,
                    hidden_states,
                )
            )
            return (
                injected_hidden_states,
                *arguments[1:],
            )

        return inject_before_mlp

    def remove_hooks(self):
        for hook_handle in self.hook_handles:
            hook_handle.remove()
        self.hook_handles.clear()
```

Keep each reusable hook helper in its own utility file if it is moved outside the controller.

Implement `LlamaProvider.attach_irm()`:

```python
def attach_irm(self, model, profile, irm_spec):
    decoder_layers = model.model.layers
    number_of_layers = len(decoder_layers)

    validate_layer_index(
        irm_spec.source_layer,
        number_of_layers,
    )

    for target_layer in irm_spec.target_layers:
        validate_layer_index(
            target_layer,
            number_of_layers,
        )

    injection_module = FeedForwardIRM(
        hidden_size=profile.hidden_size,
        target_layers=irm_spec.target_layers,
        size_modifier=irm_spec.size_modifier,
    )

    # This exact placement preserves model.irm.* checkpoint keys.
    model.model.irm = injection_module

    controller = LlamaInjectionController(
        injection_module
    )

    controller.hook_handles.append(
        model.register_forward_pre_hook(
            controller.reset_forward_state
        )
    )

    source_layer = decoder_layers[
        irm_spec.source_layer
    ]

    controller.hook_handles.append(
        source_layer.register_forward_pre_hook(
            controller.remember_source_residual
        )
    )

    controller.hook_handles.append(
        source_layer.self_attn.register_forward_hook(
            controller.compute_from_attention
        )
    )

    for target_layer in irm_spec.target_layers:
        hook = controller.create_injection_hook(
            target_layer
        )
        handle = (
            decoder_layers[target_layer]
            .post_attention_layernorm
            .register_forward_pre_hook(hook)
        )
        controller.hook_handles.append(handle)

    return InjectionHandle(
        module=injection_module,
        detach_callback=controller.remove_hooks,
    )
```

Required execution order:

```text
save decoder-block input residual
→ run self-attention
→ add attention output to saved residual
→ compute all IRM target deltas
→ reach target post-attention layer normalization
→ add the target delta before the MLP
```

Extend `ModelFactory.create_bundle()` to support `ModelVariant.IRM`. Require a non-null `IRMSpec`.

Do not migrate production entrypoints in this task. The new path must be callable directly for validation.

## Error Behavior

- Reject source or target layers outside `[0, number_of_layers)`.
- Reject an empty target list.
- Fail clearly if source residual capture did not occur.
- Fail clearly if injection runs before deltas are computed.
- Allow hooks to be detached idempotently.

## Validation

- Create base and IRM bundles from identical seeded weights.
- Disable the IRM and compare logits with the base bundle.
- Verify deltas are applied only to configured layers.
- Verify `model.state_dict()` contains `model.irm.*`.
- Update architecture and checkpoint documentation.

## Acceptance Criteria

- IRM attachment is owned entirely by `LlamaProvider`.
- Base bundles install no IRM or hooks.
- IRM bundles expose `InjectionHandle`.
- Generic factory code contains no Llama layer names.
