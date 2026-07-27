# Task 1: Define the Factory Input Configuration

## Context

The current unrestricted `Struct` allows every component to read every YAML key. The future model factory needs a small, explicit input that does not contain trainer, dataset, or output concerns.

This task introduces validated configuration objects alongside the legacy configuration path. It does not switch current entrypoints.

## Prerequisites

- Task 0 is complete and approved.
- Read `docs/configuration.md`, `docs/training_pipeline.md`, and `docs/inference_pipeline.md`.

## Detailed Description

Create immutable configuration classes, with one class per file, for:

```python
ModelSpec(
    provider: str,
    profile: str,
    weights_path: Path | None = None,
)

IRMSpec(
    source_layer: int,
    target_layers: list[int],
    size_modifier: int = 3,
    regularize_loss: bool = False,
    checkpoint_path: Path | None = None,
)

DataSpec(
    directory: Path,
    name: str,
    batch_size: int = 8,
    num_workers: int = 1,
)

TrainingSpec(
    epochs: int = 15,
    learning_rate: float = 1e-4,
    learning_rate_gamma: float = 0.85,
    gradient_accumulation_steps: int = 1,
    early_stopping_patience: int = 6,
    save_top_k: int = 3,
    validation_check_interval: float = 0.25,
    log_every_n_steps: int = 200,
    save_predictions: bool = True,
)

InferenceSpec(
    max_new_tokens: int = 100,
    do_sample: bool = True,
    temperature: float | None = None,
    top_p: float | None = None,
    repetition_penalty: float | None = None,
    prompts: list[str] = [],
)

RuntimeSpec(
    accelerator: str = "auto",
    devices: int = 1,
    number_of_nodes: int = 1,
    use_slurm: bool = False,
    seed: int = 42,
)

OutputSpec(
    root_directory: Path,
    experiment_name: str,
    enable_irm_logging: bool = False,
)

ExperimentConfig(
    model: ModelSpec,
    irm: IRMSpec | None,
    data: DataSpec | None,
    training: TrainingSpec | None,
    inference: InferenceSpec | None,
    runtime: RuntimeSpec,
    output: OutputSpec,
)
```

Put YAML parsing in a dedicated loader utility. It must:

```python
def load_experiment_config(configuration_path: Path) -> ExperimentConfig:
    raw_configuration = yaml.safe_load(
        configuration_path.read_text(encoding="utf-8")
    )

    validate_configuration_root(raw_configuration)

    return ExperimentConfig(
        model=parse_model_spec(raw_configuration["model"]),
        irm=parse_optional_irm_spec(raw_configuration.get("irm")),
        data=parse_optional_data_spec(raw_configuration.get("data")),
        training=parse_optional_training_spec(
            raw_configuration.get("training")
        ),
        inference=parse_optional_inference_spec(
            raw_configuration.get("inference")
        ),
        runtime=parse_runtime_spec(
            raw_configuration.get("runtime", {})
        ),
        output=parse_output_spec(raw_configuration["output"]),
    )
```

Each parser/validator utility must live in its own file. Reuse shared key constants rather than repeating YAML key strings.

Required validation:

- provider and profile are non-empty;
- IRM source and target layers are non-negative;
- target layers are unique and non-empty when IRM is configured;
- epochs, batch size, device count, and node count are positive;
- learning rate is positive;
- validation interval is valid for Lightning;
- required sections produce errors naming the missing section.

Add a new minimal example YAML. Do not overwrite or delete the existing legacy YAML.

Do not modify the current training or inference entrypoints.

## Error Pseudocode

```python
if not model_provider.strip():
    raise ConfigurationError(
        "model.provider must be a non-empty string"
    )

if len(set(target_layers)) != len(target_layers):
    raise ConfigurationError(
        "irm.target_layers must not contain duplicates"
    )
```

## Validation

- Load the new example into `ExperimentConfig`.
- Verify readable errors for every required validation case.
- Confirm existing scripts still use `Struct` and behave unchanged.
- Update `docs/configuration.md` with the new configuration path, clearly marked as additive and not active yet.

## Acceptance Criteria

- Configuration classes and utilities follow the one-class/one-utility-per-file rule.
- The model factory input contains no training, dataset, runtime, or output fields.
- Invalid configuration fails during loading rather than during model execution.
- Legacy entrypoints are unchanged.
