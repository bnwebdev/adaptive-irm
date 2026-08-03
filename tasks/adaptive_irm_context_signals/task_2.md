# Task 2: Prepare Adaptive Datasets

## Context

Adaptive training requires every prompt row to retain its ordered context-signal
vector through source loading, deterministic splitting, and tokenization. The
ordinary zero-signal preparation path must continue emitting the exact current
two-column pickle schema.

## Prerequisites

- Tasks 0 and 1 are complete and approved.
- Read `docs/data_pipeline.md` and the current data-preparation tests.
- Use `DataSpec.signal_columns` order and the shared signal-value validator from
  Task 0.

## Scope Boundaries

- Extend explicit source loading and tokenization for adaptive rows.
- Validate all adaptive values before writing any prepared split.
- Preserve row association and existing split proportions/random seed.
- Do not change Lightning batch shapes or training model calls in this task.
- Keep the legacy split-tokenization helper behavior unchanged unless a focused
  compatibility change is required and documented.

## Detailed Implementation Description

When `data.signal_columns` is empty, `load_source_dataset()` must continue reading
only `text`, and `tokenize_dataframe()` must continue returning exactly:

```text
Index, Tokenized_Data
```

When signal columns are configured, read `text` plus those exact columns. Validate
the complete source frame before splitting or saving:

```text
for every source row:
    values = row[data_spec.signal_columns] in configured order
    normalized = validate_context_signals(
        values,
        expected_dimension=len(data_spec.signal_columns),
        location=f"source row {row_index}",
    )
```

Store normalized vectors so splitting retains each vector with its prompt. The
tokenized output for adaptive data is:

```text
Index, Tokenized_Data, Context_Signals
```

Define reusable column-name constants in the data-preparation constants module
instead of duplicating string literals. Update tokenization interfaces explicitly
so they do not infer signal presence from arbitrary extra CSV columns.

Avoid partial prepared-data replacement: complete validation must occur before
the first output split is saved. Existing `--force` and all-or-nothing prepared
path selection remain unchanged.

## Expected Error Behavior

- Missing `text` or configured signal columns names the missing source column.
- Empty strings, booleans, non-numeric text, NaN/infinity, and values outside
  `[0, 1]` identify the source row and signal column.
- Do not clamp, reorder, infer, or fill signal values.
- A validation failure writes no new prepared split files.
- Zero-signal source files do not need signal columns and produce no empty
  `Context_Signals` column.

## Validation

- Extend data-preparation tests for:
  - exact unchanged zero-signal prepared columns;
  - adaptive column selection and configured ordering;
  - prompt/vector association after splitting;
  - normalized float vectors in every prepared split;
  - each invalid source-value case;
  - no output files after validation failure;
  - missing configured columns.
- Run:

```bash
PYTHONPATH=src python -m unittest tests.test_data_preparation
PYTHONPATH=src python -m unittest discover -s tests
```

- Update `docs/data_pipeline.md` and the relevant preparation examples in
  `README.md`.
- Inspect the unstaged diff and confirm it contains only Task 2 scope.

## Acceptance Criteria

- Adaptive prepared rows contain exactly one ordered, validated signal vector
  associated with their prompt.
- All invalid source data fails before prepared output is written.
- Splitting and tokenization retain the current deterministic behavior.
- Zero-signal raw and prepared dataset structures remain exactly compatible with
  existing experiments and artifacts.
