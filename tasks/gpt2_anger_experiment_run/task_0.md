# Task 0: Prepare GPT-2 Assets and Anger Dataset

## Context

The GPT-2 anger experiment cannot train until the public GPT-2 weights are saved
in the repository's supported base-checkpoint format and the checked-in raw CSV
is converted into the three pickle files consumed by `DataModule`.

This task prepares and verifies those prerequisites without starting training.

## Prerequisites

- The GPT-2 Anger Experiment Run plan and this task are explicitly approved.
- Read `docs/checkpoints.md`, `docs/configuration.md`,
  `docs/data_pipeline.md`, and `docs/gpt2_anger_experiment.md`.
- Use `configs/gpt2_anger_60k_all_layers.yaml` without placing credentials in
  the repository.
- Network access must be available if the GPT-2 tokenizer or weights are not
  already present in the local Hugging Face cache.

## Scope Boundaries

- Validate and use only
  `datasets/anger_QA_7b_60k/anger_60k.csv`.
- Create or reuse `default_checkpoints/gpt2.ckpt`.
- Create the train, validation, and test prepared files under the dataset's
  `tokenized/` directory.
- Do not start IRM training or inference.
- Do not change dataset text, split proportions, tokenizer behavior, model code,
  or training hyperparameters.
- Do not use `--force` when a complete, verified prepared set already exists.

## Detailed Implementation Description

First load the experiment configuration and validate the raw CSV before
downloading or writing model artifacts. Confirm that the source has 60,276 rows,
contains the required non-empty `text` column, and is the path selected by the
configuration.

If `default_checkpoints/gpt2.ckpt` is absent, run:

```bash
python src/setup.py configs/gpt2_anger_60k_all_layers.yaml
```

If it exists, load and validate it through the normal GPT-2 base-bundle
checkpoint path instead of overwriting it.

Run preparation through the supported entrypoint:

```bash
python src/tokenize_data.py configs/gpt2_anger_60k_all_layers.yaml
```

The seed-42 split of 60,276 rows is expected to produce:

```text
train:      54,248
validation:  3,014
test:        3,014
```

Inspect all three pickle files. Each must contain the expected `Index` and
`Tokenized_Data` columns; each tokenized value must be a list of integer token
identifiers. Source indices must be disjoint across splits and their union must
contain every source row exactly once.

Record the executed commands, artifact paths, row counts, and validation result
in the run-results section of `docs/gpt2_anger_experiment.md`.

Operational control flow:

```python
configuration = load_experiment_config(configuration_path)
validate_source_csv(configuration.data)

if base_checkpoint_does_not_exist:
    run_supported_setup(configuration_path)
else:
    validate_base_checkpoint_with_gpt2_bundle()

prepared_paths = run_supported_preparation(configuration_path)
validate_split_counts_columns_tokens_and_index_partition(prepared_paths)
record_preparation_evidence()
```

No new production interface is introduced by this task.

## Expected Error Behavior

- A missing CSV, missing `text` column, wrong source row count, or empty text
  value stops the task before preparation is accepted.
- A Hub/network failure is reported without inventing a successful checkpoint or
  prepared-data result.
- An existing invalid base checkpoint is reported and not silently overwritten.
- A partial prepared set causes the supported preparation workflow to rebuild
  the complete set.
- Any wrong split count, malformed token list, overlapping source index, or
  incomplete source-index union prevents task completion.
- Existing artifacts are preserved unless the supported workflow determines the
  prepared set is incomplete.

## Validation Steps

1. Load `configs/gpt2_anger_60k_all_layers.yaml` through
   `load_experiment_config`.
2. Validate the raw CSV schema, non-empty text values, and 60,276-row count.
3. Create or validate `default_checkpoints/gpt2.ckpt` by loading it into a GPT-2
   base bundle through `CheckpointIO`.
4. Run the supported tokenization command.
5. Verify the three prepared paths exist.
6. Verify row counts of 54,248, 3,014, and 3,014.
7. Verify columns, integer token lists, disjoint indices, and full index
   coverage.
8. Update `docs/gpt2_anger_experiment.md` with the actual preparation evidence.
9. Inspect `git diff` and confirm repository edits contain only this approved
   task's documentation/status changes; generated ignored artifacts are listed
   separately.

## Acceptance Criteria

- The GPT-2 base checkpoint is present and loadable.
- All three tokenized datasets are present and structurally valid.
- The split counts and source-index partition exactly match expectations.
- No training or inference has started.
- Current-system experiment documentation records what was actually prepared.
- The task's repository changes remain unstaged.
