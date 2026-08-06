# Task 1: Prepare the Held-Out Crisis Inference Dataset

## Context

The original crisis TSV retains separate `generated_question`, `tweet_text`, and
`crisis_type` fields, while training used concatenated text and saved original row
indices in prepared pickle splits. A retained one-time script can use those saved
indices to create a test-only question CSV without guessing how concatenated text
should be parsed.

## Prerequisites and Scope Boundaries

- Task 0 must be done and this task explicitly approved.
- Read `docs/data_pipeline.md` and `docs/gpt2_crisis_experiment.md`.
- Require the exact original TSV and saved prepared train and test split files
  from the completed training run. Do not recompute or replace split membership.
- Use test rows as candidates; do not include validation rows in the evaluation
  input.
- Remove questions whose normalized value occurs in training and deduplicate the
  remaining normalized questions deterministically.
- Preserve original question text and derive signal columns from `crisis_type` in
  the configuration's exact order.
- Keep the one-time script in repository history. Do not generalize it into a new
  production data-preparation framework or alter existing training data.

## Detailed Implementation Description

Add a clearly named script, for example
`src/prepare_crisis_comparison_dataset.py`, with explicit CLI paths for the
experiment configuration, original TSV, and output CSV. Resolve prepared train and
test paths through the shared path builder rather than duplicating suffixes.

Load `Index` values from the saved training and test frames. Validate that every
index is an integer, unique within its split, in range for the TSV, and that the
two sets are disjoint. Select TSV rows positionally with those indices because
prepared `Index` represents the original source row position.

Build a set of normalized training questions. For test candidates, remove every
question in that set and keep the first occurrence of each remaining normalized
question in saved test order. Validate non-empty `generated_question` and known
`crisis_type` values. Convert `crisis_type` to one-hot columns using the exact
configured `data.signal_columns` order and write:

```text
question,wildfires,cyclones,earthquakes,hurricanes,floods
```

Print an audit summary containing raw train/test counts, unique normalized train
question count, removed-overlap count, removed-test-duplicate count, final count,
and per-category final counts. The script must refuse to overwrite an existing
output unless an explicit `--force` flag is passed.

```python
configuration = load_experiment_config(configuration_path)
prepared_paths = build_prepared_dataset_paths(configuration.data)
training_indices = load_and_validate_indices(prepared_paths.train)
test_indices = load_and_validate_indices(prepared_paths.test)
raw_rows = load_original_tsv(tsv_path)
training_questions = {
    normalize_question(raw_rows.iloc[index].generated_question)
    for index in training_indices
}
selected_rows = []
seen_test_questions = set()
for index in test_indices:
    row = raw_rows.iloc[index]
    normalized_question = normalize_question(row.generated_question)
    if normalized_question in training_questions:
        continue
    if normalized_question in seen_test_questions:
        continue
    selected_rows.append(build_inference_row(row, signal_columns))
    seen_test_questions.add(normalized_question)
write_csv_without_overwrite(selected_rows, output_path, force)
```

## Expected Error Behavior

- Missing input files/columns, invalid or out-of-range indices, train/test index
  overlap, empty questions, unknown crisis categories, or invalid configured
  signal order stop before writing output.
- A source/prepared row-count mismatch is reported rather than silently dropping
  an index.
- An existing output is preserved unless `--force` is explicitly supplied.
- An empty final dataset is rejected.
- Partial output is not accepted as a successful preparation artifact.

## Validation Steps and Acceptance Criteria

1. Add focused tests for normalization, saved-index mapping, overlap removal,
   deterministic deduplication, signal ordering, and error behavior.
2. Run the script against the completed experiment artifacts.
3. Verify every output question is absent from the normalized training-question
   set and unique within the output.
4. Verify every row comes from the saved test index set and has exactly one active
   signal in configured order.
5. Record the command, paths, audit counts, and output schema in
   `docs/gpt2_crisis_experiment.md`.
6. Inspect the diff for Task 1 scope only and leave all changes unstaged.

The task is accepted when the retained script and its tests pass and the generated
CSV is a deterministic, audited collection of unique held-out test questions ready
for dataset-driven inference.
