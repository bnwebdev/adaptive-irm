# Task 10: Use ModelFactory Tokenizer for Data Preparation

## Context

Make dataset preparation an explicit workflow. It must use the tokenizer selected by `ModelFactory` without loading a model. Training must only consume prepared data.

This task also corrects the current validation/test output-name mismatch.

## Prerequisites

- Tasks 0–9 are complete and approved.
- Read `docs/data_pipeline.md` and the tokenizer sections of `docs/configuration.md`.

## Detailed Description

Create a `PreparedDatasetPaths` value class and a `DatasetPreparer` class in separate files.

Expected split names:

```text
train
validation
test
```

Implement expected paths:

```python
def build_prepared_dataset_paths(
    data_spec: DataSpec,
) -> PreparedDatasetPaths:
    tokenized_directory = (
        data_spec.directory / "tokenized"
    )

    return PreparedDatasetPaths(
        train=tokenized_directory
        / f"{data_spec.name}_train.pkl",
        validation=tokenized_directory
        / f"{data_spec.name}_val.pkl",
        test=tokenized_directory
        / f"{data_spec.name}_test.pkl",
    )
```

The path builder must live in its own file.

Implement preparation:

```python
class DatasetPreparer:
    def prepare(
        self,
        data_spec: DataSpec,
        tokenizer: PreTrainedTokenizerBase,
        force: bool = False,
    ) -> PreparedDatasetPaths:
        prepared_paths = build_prepared_dataset_paths(
            data_spec
        )

        if prepared_paths.all_exist() and not force:
            return prepared_paths

        source_data = load_source_dataset(data_spec)
        split_data = split_dataset(
            source_data,
            random_seed=42,
        )

        for split_name, split_frame in split_data.items():
            tokenized_frame = tokenize_dataframe(
                dataframe=split_frame,
                tokenizer=tokenizer,
            )
            save_tokenized_split(
                dataframe=tokenized_frame,
                output_path=prepared_paths.for_split(
                    split_name
                ),
            )

        return prepared_paths
```

Every reusable operation in the pseudocode must be a dedicated utility file. Reuse existing splitting/tokenization logic where correct rather than duplicating it.

Use these proportions to preserve current intended behavior:

```text
train: 90%
validation: 5%
test: 5%
random seed: 42
```

Route tokenizer construction through the public factory:

```python
def prepare_data(
    configuration_path: Path,
    force: bool,
) -> None:
    configuration = load_experiment_config(
        configuration_path
    )

    if configuration.data is None:
        raise ConfigurationError(
            "Data preparation requires a data section"
        )

    model_factory = create_default_model_factory()
    tokenizer = model_factory.create_tokenizer(
        configuration.model
    )

    DatasetPreparer().prepare(
        data_spec=configuration.data,
        tokenizer=tokenizer,
        force=force,
    )
```

`create_tokenizer()` must not call `create_base_model()`.

Remove temporary automatic preparation from Task 9. Training must validate prepared paths:

```python
missing_paths = find_missing_prepared_paths(
    configuration.data
)

if missing_paths:
    raise MissingPreparedDatasetError(
        "Prepared dataset files are missing. Run:\n"
        f"python src/tokenize_data.py "
        f"{configuration_path}\n"
        f"Missing files: {missing_paths}"
    )
```

Keep `tokenize_data.py` as a thin argument wrapper and add `--force`.

## Validation

- Confirm tokenizer creation does not instantiate a model.
- Confirm a second run without `--force` reuses existing files.
- Confirm `--force` recreates files.
- Verify validation data is written to `_val.pkl` and test data to `_test.pkl`.
- Verify training never creates or modifies split/tokenized files.
- Update data, training, and configuration documentation.

## Acceptance Criteria

- All tokenizers are selected through `ModelFactory`.
- Data preparation is explicit and idempotent by default.
- Training reports an actionable missing-data error.
- The validation/test naming mismatch is corrected and documented.
