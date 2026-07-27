# Task 5: Expose IRM Through InjectionHandle

## Context

External training and inference code currently relies on the internal path `model.model.irm`. Introduce a model-independent IRM contract and public handle before changing how IRM is attached to Llama.

The legacy injected Llama remains active in this task.

## Prerequisites

- Tasks 0–4 are complete and approved.
- Read `docs/model_architecture.md`, `docs/training_pipeline.md`, and `docs/inference_pipeline.md`.

## Detailed Description

Create one abstract class per file:

```python
class InjectionModule(nn.Module, ABC):
    @abstractmethod
    def compute(
        self,
        source_hidden_states: torch.Tensor,
    ) -> None:
        ...

    @abstractmethod
    def apply(
        self,
        layer_index: int,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        ...

    @abstractmethod
    def set_enabled(self, enabled: bool) -> None:
        ...

    @abstractmethod
    def diagnostics(self) -> dict[str, Any]:
        ...
```

Move the current network into `FeedForwardIRM`:

```python
class FeedForwardIRM(InjectionModule):
    def __init__(
        self,
        hidden_size: int,
        target_layers: list[int],
        size_modifier: int = 3,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.target_layers = list(target_layers)
        self.enabled = True
        self.latest_deltas = None

        expanded_size = hidden_size * size_modifier

        self.network = nn.Sequential(
            nn.Linear(hidden_size, expanded_size),
            nn.ReLU(),
            nn.Linear(expanded_size, expanded_size),
            nn.ReLU(),
            nn.Linear(expanded_size, expanded_size),
            nn.ReLU(),
            nn.Linear(expanded_size, expanded_size),
            nn.ReLU(),
            nn.Linear(
                expanded_size,
                hidden_size * len(target_layers),
            ),
        )
```

Preserve the existing delta layout:

```python
def compute(self, source_hidden_states):
    batch_size = source_hidden_states.shape[0]
    network_output = self.network(source_hidden_states)

    self.latest_deltas = network_output.view(
        batch_size,
        -1,
        self.hidden_size,
        len(self.target_layers),
    )
```

Apply a configured layer delta:

```python
def apply(self, layer_index, hidden_states):
    if not self.enabled:
        return hidden_states

    if self.latest_deltas is None:
        raise RuntimeError(
            "IRM.compute() must run before a delta is applied"
        )

    if layer_index not in self.target_layers:
        raise ValueError(
            f"Layer {layer_index} is not an IRM target layer"
        )

    delta_position = self.target_layers.index(layer_index)
    layer_delta = self.latest_deltas[
        :, :, :, delta_position
    ]

    if layer_delta.shape != hidden_states.shape:
        raise RuntimeError(
            "IRM delta shape does not match hidden-state shape"
        )

    return hidden_states + layer_delta
```

Create `InjectionHandle` in its own file:

```python
class InjectionHandle:
    def __init__(
        self,
        module: InjectionModule,
        detach_callback: Callable[[], None] | None = None,
    ):
        self.module = module
        self.detach_callback = detach_callback

    def parameters(self):
        return self.module.parameters()

    def enable(self) -> None:
        self.module.set_enabled(True)

    def disable(self) -> None:
        self.module.set_enabled(False)

    def diagnostics(self) -> dict[str, Any]:
        return self.module.diagnostics()

    def detach(self) -> None:
        if self.detach_callback is not None:
            self.detach_callback()
```

Update the legacy injected model to construct `FeedForwardIRM` and expose:

```python
def get_injection_handle(self) -> InjectionHandle:
    return InjectionHandle(self.model.irm)
```

Update migrated external callers to use this method. Internal decoder layers may still retain a direct module reference until the legacy implementation is removed.

Move tensor-logging conversion out of the neural module. `diagnostics()` should return tensor data; a later reporter decides how to write or visualize it.

Do not select devices inside `FeedForwardIRM`. As a registered submodule, it must follow `model.to(device)`.

## Validation

- Verify compute/apply tensor shapes with small tensors.
- Verify disabled application returns the exact original tensor.
- Verify applying before compute produces the required error.
- Verify handle parameters are exactly the IRM parameters.
- Update IRM architecture, training, inference, and logging documentation.

## Acceptance Criteria

- External code has a supported handle instead of a new `model.model.irm` dependency.
- IRM contains no environment/device checks.
- Existing legacy injected behavior remains operational.
- Each class and utility follows repository file-splitting rules.
