# Architecture Refactoring

## Goal

Restructure the project around one public `ModelFactory` that can create:

- a base-model bundle for inference and evaluation;
- an IRM-enabled bundle for inference and IRM-only training.

Model-family-specific behavior will live behind `ModelProvider` implementations. Shared training, inference, data preparation, and checkpoint workflows will operate on model-independent bundles.

## Current Problems

- Configuration is a large, unvalidated `Struct` shared by unrelated components.
- Training and inference directly import concrete Llama and tokenizer classes.
- External code reaches into `model.model.irm`.
- Hugging Face Llama implementation code is copied into the repository.
- The Hugging Face causal model and PyTorch Lightning training task are combined.
- Dataset preparation runs automatically during training.
- Adding another model family would require edits across setup, tokenization, training, inference, and configuration.

Task 0 will document the exact current behavior before migration work begins.

## Target Control Flow

```python
configuration = load_experiment_configuration("experiment.yaml")
model_factory = create_default_model_factory()

base_bundle = model_factory.create_bundle(
    model_spec=configuration.model,
    variant=ModelVariant.BASE,
)

irm_bundle = model_factory.create_bundle(
    model_spec=configuration.model,
    variant=ModelVariant.IRM,
    irm_spec=configuration.irm,
)

InferenceRunner().compare(
    base_bundle=base_bundle,
    irm_bundle=irm_bundle,
    inference_spec=configuration.inference,
)

IRMTrainingRunner().train(
    model_bundle=irm_bundle,
    training_spec=configuration.training,
)
```

## Fixed Decisions

- `ModelFactory` is the only public model and tokenizer construction entrypoint.
- `ModelProvider` implementations own model-family-specific profile resolution, construction, and IRM attachment.
- Only `LlamaProvider` will be implemented during this migration.
- Base bundles support inference and evaluation, not full-model fine-tuning.
- IRM bundles support inference and IRM-only training.
- The current full `{"state_dict": ...}` checkpoint format remains unchanged.
- Future IRM-only checkpoint work will be isolated behind `CheckpointIO`.
- Migrated training targets local, single-node execution. The legacy SLURM branch
  will not be preserved.
- Each task is implemented and reviewed separately.
- Documentation describes the current completed state after every task.

## Planned Public Interfaces

```python
class ModelProvider(ABC):
    def resolve_profile(self, profile_name): ...
    def create_tokenizer(self, resolved_profile): ...
    def create_base_model(self, resolved_profile): ...
    def attach_irm(self, model, resolved_profile, irm_spec): ...


class ModelFactory:
    def create_tokenizer(self, model_spec): ...
    def create_bundle(self, model_spec, variant, irm_spec=None): ...


@dataclass
class ModelBundle:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    profile: ResolvedModelProfile
    variant: ModelVariant
    injection: InjectionHandle | None
```

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Document the current implementation | Establish accurate current-state documentation before refactoring. |
| 1 | Define the factory input configuration | Introduce small, validated configuration contracts. |
| 2 | Isolate Llama model values in a profile resolver | Remove model architecture facts from experiment configuration. |
| 3 | Add provider registry and model factory | Introduce the abstract factory boundary without switching runtime behavior. |
| 4 | Migrate tokenizer and base model creation | Route non-IRM construction through the factory. |
| 5 | Expose IRM through InjectionHandle | Remove external knowledge of `model.model.irm`. |
| 6 | Implement Llama provider IRM attachment | Attach IRM to Hugging Face Llama using provider-owned hooks. |
| 7 | Unify base and IRM inference | Use one model-independent inference runner. |
| 8 | Add model-independent IRM training task | Separate Lightning training from the language model. |
| 9 | Migrate training to ModelFactory | Switch production training to bundles and the generic task. |
| 10 | Use ModelFactory tokenizer for data preparation | Separate explicit data preparation from training. |
| 11 | Remove inactive legacy model implementations | Delete unreachable copied and legacy code. |
| 12 | Explain model providers and migration workflow | Finalize developer-facing architecture documentation. |

## Completion Criteria

- Model and tokenizer construction occurs only through `ModelFactory`.
- Model-family-specific layer knowledge exists only inside its provider.
- Base and IRM inference use the same prompts, tokenizer settings, and generation configuration.
- Only IRM parameters are trainable during IRM training.
- Training does not create or overwrite prepared datasets.
- Current checkpoint loading and saving remains supported.
- Adding a future provider does not require runner or dataset changes.
- All current implementation documentation is accurate.

## Task Files

- [Task 0](../tasks/architecture_refactoring/task_0.md)
- [Task 1](../tasks/architecture_refactoring/task_1.md)
- [Task 2](../tasks/architecture_refactoring/task_2.md)
- [Task 3](../tasks/architecture_refactoring/task_3.md)
- [Task 4](../tasks/architecture_refactoring/task_4.md)
- [Task 5](../tasks/architecture_refactoring/task_5.md)
- [Task 6](../tasks/architecture_refactoring/task_6.md)
- [Task 7](../tasks/architecture_refactoring/task_7.md)
- [Task 8](../tasks/architecture_refactoring/task_8.md)
- [Task 9](../tasks/architecture_refactoring/task_9.md)
- [Task 10](../tasks/architecture_refactoring/task_10.md)
- [Task 11](../tasks/architecture_refactoring/task_11.md)
- [Task 12](../tasks/architecture_refactoring/task_12.md)
