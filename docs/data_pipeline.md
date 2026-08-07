# Data Pipeline

## Raw Input and Splitting

Dataset preparation is an explicit workflow using a validated experiment
configuration:

```bash
python3 src/tokenize_data.py configs/training.example.yaml
```

Pass `--force` to recreate all prepared files. Without `--force`,
`DatasetPreparer` returns immediately when all three prepared files already exist.
If any prepared file is missing, it recreates all three splits so they remain a
consistent set.

The workflow expects:

```text
{data.directory}/{data.name}.csv
```

The CSV must contain a `text` column. For an ordinary zero-signal experiment,
`load_source_dataset` reads only that column and `split_dataset` uses scikit-learn
`train_test_split` twice with random seed 42:

```text
all rows
  -> 95% initial train, 5% test
  -> initial train becomes 90% final train, 5% validation
```

Splitting occurs in memory. The explicit workflow does not create intermediate
split CSV files. A missing source file and a missing `text` column are reported by
pandas before any tokenized output is written.

For an adaptive experiment, `data.signal_columns` selects additional CSV columns
in the exact order used by the IRM signal vector. Source loading converts each cell
to a float and validates it as finite and within `[0, 1]`. Empty, boolean,
non-numeric, non-finite, and out-of-range cells fail with their source row and
column name. The complete source is validated before splitting or saving, so a
validation failure creates no prepared split files. Unlisted CSV columns are
ignored and signals are never reordered, filled, clamped, or inferred.

Random splitting remains the default for adaptive data and produces the same
seeded row membership as zero-signal preparation. Setting
`data.signal_stratification.enabled: true` selects the deterministic signal-aware
splitter. It derives multilabel features for each signal's inactive/active state,
low/medium/high active range using fixed one-third and two-third boundaries, and
the row's zero/one/multiple-active category. The splitter assigns these labels in
the same two-stage 90/5/5 sizes while approximately preserving every derived
marginal. It therefore handles all-zero, one-hot, intermediate-severity, and
simultaneously active vectors without treating complete floating-point vectors as
classes.

Signal-aware splitting requires at least 20 rows and at least 20 occurrences of
every derived group that appears. This ensures each five-percent split can receive
approximately one example from the group. Undersized data or a rarer group raises
an explicit error before any prepared output is written; it never falls back to
random splitting.

## Tokenization and Saved Mapping

`prepare_data` loads the validated configuration and asks `ModelFactory` for the
tokenizer selected by `ModelSpec`. Tokenizer creation does not instantiate a
language model. `DatasetPreparer` calls the tokenizer with
`add_special_tokens=True` and `padding=False`. Each saved frame contains the source
row index in `Index` and its token list in `Tokenized_Data`. Zero-signal prepared
frames retain exactly those two columns. Adaptive frames contain exactly one
additional `Context_Signals` column holding the ordered normalized float tuple for
the same source row:

```text
zero-signal: Index, Tokenized_Data
adaptive:    Index, Tokenized_Data, Context_Signals
```

Splitting moves the source row and its vector together; tokenization does not sort,
aggregate, duplicate, or independently shuffle signals. Adaptive training consumes
the same `Context_Signals` vector defensively from each prepared row.

Prepared paths are represented by `PreparedDatasetPaths`:

```text
tokenized train split      -> tokenized/{name}_train.pkl
tokenized validation split -> tokenized/{name}_val.pkl
tokenized test split       -> tokenized/{name}_test.pkl
```

The former validation/test source swap is corrected. `DataModule` and preparation
share `build_prepared_dataset_paths`, so validation consumes the validation split
and test consumes the test split.

Training never creates or modifies raw, split, or tokenized data. Before seeding or
model construction it verifies that all three prepared paths exist. A missing file
raises `MissingPreparedDatasetError` with the preparation command and every missing
path.

## Held-Out Crisis Question Export

`src/prepare_crisis_comparison_dataset.py` is a retained experiment script that
builds an inference CSV from the exact saved crisis train/test membership. It uses
`build_prepared_dataset_paths`, reads original source positions from the prepared
`Index` columns, and never reconstructs or reruns the split. Test questions are
removed when their trimmed, whitespace-collapsed, Unicode-case-folded value occurs
in training, then deduplicated in saved test order. The output retains the first
question's original spelling and creates one-hot columns in the configured crisis
signal order. See `docs/gpt2_crisis_experiment.md` for the required paths, command,
schema, and audit output.

## Dataset Items and Batching

`src/lightning/data_set.py:DataSet` reads token lists through the shared
`Tokenized_Data` column name rather than a positional column. The maximum sequence
length and expected signal dimension are provided explicitly from the model bundle
and validated experiment. Current Llama profiles use 128. GPT-2 defaults to its
1024-token profile limit, while `configs/gpt2.example.yaml` selects 128 to reduce
practical training memory use. The override affects truncation and padding but does
not resize GPT-2's pretrained position embeddings.

For a token list shorter than the maximum, the implementation appends EOS once.
At the exact boundary or above it, the sequence is capped at the maximum without
adding another token. `input_ids` and labels contain identical, independently
owned token sequences. The Hugging Face causal language model performs the only
next-token shift when calculating loss.

`pad_to_longest` is named dynamically but always pads every batch to the configured
maximum. Inputs use the tokenizer pad ID, while labels use `-100` at artificial
padding positions so Hugging Face cross-entropy ignores them. A real EOS appended
to a short sequence remains a normal vocabulary target. The attention mask
contains one through each input's length and zero afterward. Ordinary dataset
items and batches retain their existing forms:

```text
item:  (input_ids, labels)
batch: (padded_input_ids, attention_mask, padded_labels)
```

For a positive signal dimension, `DataSet` requires `Context_Signals`, validates
the selected row again, and returns the ordered vector as a third item value. The
collator stacks those vectors without reordering them and uses `torch.float32`:

```text
item:  (input_ids, labels, context_signals)
batch: (padded_input_ids, attention_mask, padded_labels,
        context_signals_tensor[batch_size, signal_dimension])
```

A missing or malformed adaptive column fails with the prepared source index. A
zero-signal dataset rejects a non-empty `Context_Signals` column rather than
silently discarding it. Because the signal matrix is a normal batch tensor,
Lightning moves it to the selected training device with the token tensors.

The training loader shuffles; validation and test loaders do not. All use
`DataSpec.batch_size`, `DataSpec.num_workers`, `pin_memory=True`, and the dataset
collator.

Only artificial batch padding is masked in labels. Every real sequence position,
including a terminal EOS, remains supervised.
