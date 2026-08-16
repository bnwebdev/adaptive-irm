# Task 0: Prepare the Crossed Multi-Signal Edge-Case Dataset

## Context

The IRM was trained only on one-hot crisis vectors, so multi-active vectors are
out of distribution. A crossed design that applies every condition to the same
balanced held-out question panel is needed to isolate signal effects from prompt
and source-category imbalance.

## Prerequisites and Scope Boundaries

- This task must be explicitly approved and no other repository task may remain
  actively in progress.
- Read `docs/data_pipeline.md`, `docs/configuration.md`, and
  `docs/gpt2_crisis_experiment.md` before implementation.
- Use `datasets/crisis/comparison_input.csv` as the candidate pool and preserve
  its exact question text and configured signal-column order.
- Select only rows that are already unique and one-hot. Do not read questions
  from training or validation data and do not modify existing comparison files.
- Prepare inference data only. Do not load a model, run inference, retrain, or
  implement semantic analysis.
- Keep experiment-specific preparation separate from the reusable training data
  pipeline. Reuse existing configuration, signal-validation, and question-
  normalization utilities where applicable.

## Detailed Implementation Description

Add a retained preparation entry point named clearly for this experiment. It
must accept the experiment configuration, source comparison input, destination
inference CSV, destination manifest CSV, and optional seed. It must refuse to
overwrite either output unless an explicit `--force` option is supplied.

Validate the source header, non-empty questions, uniqueness, and exact one-hot
vectors. Recover each source crisis from its one-hot vector. Within each of the
five source-crisis groups, deterministically select 20 questions using seed 42.
Selection must be stable for identical input bytes and independent of dictionary
or set iteration order. Preserve a deterministic panel order and record a stable
question identifier.

Enumerate the complete binary signal space from the configured five signal
columns:

1. one all-zero vector;
2. all five one-hot vectors;
3. all 10 two-signal combinations;
4. all 10 three-signal combinations;
5. all five four-signal combinations;
6. one all-five vector.

Order conditions by family, active count, and configured signal-column order.
For every condition, emit all 100 panel questions. The inference CSV must retain
the currently supported exact schema:

```text
question,wildfires,cyclones,earthquakes,hurricanes,floods
```

The manifest must contain one row per inference row with a stable question ID,
stable condition ID, question, source crisis, condition family, active count,
ordered active-signal names, whether the active set includes the source crisis,
and the exact five signal values. The exact `(question, five signal values)` key
must be unique and must join one-to-one with the inference input.

```python
source_rows = load_and_validate_one_hot_comparison_input(source_path)
panel = select_seeded_questions_per_source_crisis(
    source_rows,
    count_per_crisis=20,
    seed=42,
)
conditions = (
    build_zero_condition()
    + build_one_hot_conditions()
    + build_all_binary_multi_signal_conditions()
)
for condition in conditions:
    for question in panel:
        write_inference_row(question.text, condition.signal_values)
        write_manifest_row(question, condition)
validate_crossed_artifacts(panel, conditions, input_rows, manifest_rows)
```

## Expected Error Behavior

- Missing files or columns, extra columns, blank or duplicate questions, invalid
  numbers, non-one-hot source rows, or an unknown signal order stop before output.
- Fewer than 20 candidates in any source crisis fails with the category and
  available count; no replacement sampling is allowed.
- Non-binary generated signals, duplicate conditions, duplicate join keys, an
  incorrect condition count, or a
  row-count mismatch rejects the generated artifacts.
- Existing output files remain unchanged unless `--force` is explicit.
- A failure while preparing either artifact must not leave one new artifact
  presented as a complete pair.

## Validation Steps and Acceptance Criteria

1. Add focused tests for source validation, deterministic balanced selection,
   complete binary condition enumeration, ordering, joins,
   overwrite protection, and failure behavior.
2. Generate `datasets/crisis/multi_signal_edge_input.csv` and
   `datasets/crisis/multi_signal_edge_manifest.csv` from the audited comparison
   input with seed 42.
3. Verify 100 panel questions, 20 per source crisis, 32 conditions, 100 rows per
   condition, 32 rows per question, and 3,200 rows total.
4. Verify every one of the `2^5 = 32` binary vectors occurs exactly once per
   question: counts by active signals must be `1, 5, 10, 10, 5, 1`.
5. Verify input and manifest order and one-to-one join keys exactly match.
6. Update `docs/data_pipeline.md` and `docs/gpt2_crisis_experiment.md` with the
   retained command, selection audit, schemas, counts, and provenance.
7. Run focused tests, inspect the diff for Task 0 scope only, and leave all
   changes unstaged.

The task is accepted only when the deterministic preparation implementation,
tests, 3,200-row input, manifest, and documentation agree exactly.
