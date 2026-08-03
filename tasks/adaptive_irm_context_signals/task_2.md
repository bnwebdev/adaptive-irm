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
- Add optional signal-aware splitting behind the single validated
  `signal_stratification.enabled` switch.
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

This association is the training contract: after shuffling and batching, row
`i`'s `Context_Signals` must be collated beside row `i`'s tokens and labels. No
preparation step may sort, aggregate, duplicate, or independently shuffle the
signal vectors.

Define reusable column-name constants in the data-preparation constants module
instead of duplicating string literals. Update tokenization interfaces explicitly
so they do not infer signal presence from arbitrary extra CSV columns.

Avoid partial prepared-data replacement: complete validation must occur before
the first output split is saved. Existing `--force` and all-or-nothing prepared
path selection remain unchanged.

When signal stratification is disabled, call the current random split path
unchanged. When enabled, derive deterministic internal multilabel features from
each validated signal vector. At minimum the derived representation must capture:

```text
- whether each signal position is zero or active;
- a coarse numeric range for every active signal value;
- whether the row has zero, one, or multiple active signal positions.
```

Use fixed implementation constants or a deterministic data-derived method for
the coarse numeric ranges. These mechanics must not appear in user YAML. Apply a
multilabel-aware split algorithm in the same two-stage 90/5/5 proportions so the
train, validation, and test splits approximately preserve these marginals.

This approach must handle all of the following through the same `enabled: true`
configuration:

```text
[0, 0, 0]       -> no active signal
[0, 1, 0]       -> one-hot signal
[0, 0.4, 0]     -> intermediate numeric value
[0.8, 0, 0.5]   -> simultaneous active signals
```

Do not use the complete floating-point vector as a single stratification class;
that would create rare or unique classes for intermediate and combined values.
Document any added dependency or implement the focused deterministic splitter in
its own utility file.

## Expected Error Behavior

- Missing `text` or configured signal columns names the missing source column.
- Empty strings, booleans, non-numeric text, NaN/infinity, and values outside
  `[0, 1]` identify the source row and signal column.
- Do not clamp, reorder, infer, or fill signal values.
- A validation failure writes no new prepared split files.
- Zero-signal source files do not need signal columns and produce no empty
  `Context_Signals` column.
- Signal-aware splitting reports when the dataset is too small or a derived
  signal group is too rare to produce meaningful requested splits. It must not
  silently fall back to random splitting.

## Validation

- Extend data-preparation tests for:
  - exact unchanged zero-signal prepared columns;
  - adaptive column selection and configured ordering;
  - prompt/vector association after splitting;
  - disabled stratification exactly preserves the current seeded random split;
  - enabled stratification handles one-hot, all-zero, intermediate, and
    simultaneous vectors;
  - enabled stratification approximately preserves per-signal activity, numeric
    ranges, and zero/one/multiple-active proportions in every split;
  - rare-data failure is explicit and writes no output;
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
- Adaptive experiments can opt into robust signal-aware splitting with only
  `signal_stratification.enabled: true`.
- Zero-signal raw and prepared dataset structures remain exactly compatible with
  existing experiments and artifacts.
