# Task 9: Migrate Training to ModelFactory

## Context

Switch production training to the new configuration, factory-created IRM bundle, and generic Lightning task.

For this task only, preserve automatic legacy data preparation when prepared data is absent. Task 10 removes that behavior separately.

## Prerequisites

- Tasks 0–8 are complete and approved.
- Read current and additive sections in `docs/training_pipeline.md`, `docs/data_pipeline.md`, and `docs/checkpoints.md`.

## Detailed Description

Refactor `DataModule` to receive only explicit dependencies:

```python
class DataModule(LightningDataModule):
    def __init__(
        self,
        data_spec: DataSpec,
        tokenizer: PreTrainedTokenizerBase,
        maximum_sequence_length: int,
    ):
        super().__init__()
        self.data_spec = data_spec
        self.tokenizer = tokenizer
        self.maximum_sequence_length = (
            maximum_sequence_length
        )
```

Move prepared-path construction to reusable path utilities, one utility per file. `DataModule` must not read model configuration dictionaries.

Implement training orchestration:

```python
def train(configuration_path: Path) -> None:
    configuration = load_experiment_config(
        configuration_path
    )
    validate_training_sections(configuration)

    seed_everything(
        configuration.runtime.seed,
        workers=True,
    )

    model_factory = create_default_model_factory()
    model_bundle = model_factory.create_bundle(
        model_spec=configuration.model,
        variant=ModelVariant.IRM,
        irm_spec=configuration.irm,
    )

    input_checkpoint_path = select_input_checkpoint(
        model_spec=configuration.model,
        irm_spec=configuration.irm,
    )

    if input_checkpoint_path is not None:
        CheckpointIO().load(
            model_bundle,
            input_checkpoint_path,
        )

    temporarily_prepare_legacy_data_when_missing(
        configuration=configuration,
        tokenizer=model_bundle.tokenizer,
    )

    data_module = DataModule(
        data_spec=configuration.data,
        tokenizer=model_bundle.tokenizer,
        maximum_sequence_length=(
            model_bundle.profile.maximum_sequence_length
        ),
    )

    training_task = CausalLMTrainingTask(
        model_bundle=model_bundle,
        training_spec=configuration.training,
    )

    trainer = create_trainer(configuration)
    trainer.fit(
        training_task,
        datamodule=data_module,
    )
```

`validate_training_sections()` must require `irm`, `data`, and `training` sections and name the missing section.

`select_input_checkpoint()` must choose:

```python
if irm_spec.checkpoint_path is not None:
    return irm_spec.checkpoint_path

return model_spec.weights_path
```

Put trainer creation in one dedicated factory class or utility, consistent with the one-class/one-utility-per-file rule:

```python
trainer_arguments = {
    "accelerator": configuration.runtime.accelerator,
    "devices": configuration.runtime.devices,
    "num_nodes": configuration.runtime.number_of_nodes,
    "accumulate_grad_batches": (
        configuration.training
        .gradient_accumulation_steps
    ),
    "max_epochs": configuration.training.epochs,
    "val_check_interval": (
        configuration.training
        .validation_check_interval
    ),
    "log_every_n_steps": (
        configuration.training.log_every_n_steps
    ),
    "callbacks": build_training_callbacks(
        configuration.training,
        configuration.output,
    ),
    "logger": build_training_loggers(
        configuration.output
    ),
}

if configuration.runtime.use_slurm:
    trainer_arguments["plugins"] = [
        SLURMEnvironment(
            requeue_signal=signal.SIGHUP
        )
    ]
    trainer_arguments["strategy"] = "ddp"
```

Convert `injected_train.py` into argument parsing plus a call to the training runner. Remove:

- concrete Llama/tokenizer imports;
- direct IRM member access;
- manual freeze loops;
- direct YAML-to-`Struct` conversion;
- inline trainer construction.

## Validation

- Exercise configuration validation for missing sections.
- Load a current-shaped checkpoint with `strict=False`.
- Run a one-batch training smoke path.
- Confirm only handle parameters are trainable.
- Confirm local and SLURM trainer arguments retain existing behavior.
- Update training, configuration, data, and checkpoint documentation.

## Acceptance Criteria

- Production training constructs models through `ModelFactory`.
- Production training uses `CausalLMTrainingTask`.
- `DataModule` receives explicit typed inputs.
- No model-family logic exists in the trainer builder.
- Temporary automatic data preparation is clearly labelled for removal in Task 10.
