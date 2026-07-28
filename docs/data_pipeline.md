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

The CSV must contain a `text` column. `load_source_dataset` reads that column and
`split_dataset` uses scikit-learn `train_test_split` twice with random seed 42:

```text
all rows
  -> 95% initial train, 5% test
  -> initial train becomes 90% final train, 5% validation
```

Splitting occurs in memory. The explicit workflow does not create intermediate
split CSV files. A missing source file and a missing `text` column are reported by
pandas before any tokenized output is written.

## Tokenization and Saved Mapping

`prepare_data` loads the validated configuration and asks `ModelFactory` for the
tokenizer selected by `ModelSpec`. Tokenizer creation does not instantiate a
language model. `DatasetPreparer` calls the tokenizer with
`add_special_tokens=True` and `padding=False`. Each saved frame contains the source
row index in `Index` and its token list in `Tokenized_Data`.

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

## Dataset Items and Batching

`src/lightning/data_set.py:DataSet` reads a pickle and assumes the token list is the
second DataFrame column (`iloc[1]`). The maximum sequence length is provided
explicitly from the model bundle. Current Llama profiles use 128. GPT-2 defaults
to its 1024-token profile limit, while `configs/gpt2.example.yaml` selects 128 to
reduce practical training memory use. The override affects truncation and padding
but does not resize GPT-2's pretrained position embeddings.

For a token list no longer than the maximum, the implementation appends EOS and
returns the original-length prefix as `input_ids` and the one-position-shifted
prefix as labels. For a longer list, both are truncated to the maximum, with labels
starting at the second token.

`pad_to_longest` is named dynamically but always pads every batch to the configured
maximum. Inputs and targets use the tokenizer pad ID. The attention mask contains
one through each input's length and zero afterward. It returns:

```text
(padded_input_ids, attention_mask, padded_shifted_labels)
```

The training loader shuffles; validation and test loaders do not. All use
`DataSpec.batch_size`, `DataSpec.num_workers`, `pin_memory=True`, and the dataset
collator.

One additional interaction remains: the Hugging Face causal model's loss performs
the standard logits/labels shift even though `DataSet` has already shifted labels.
Padding labels are the pad token ID rather than `-100`, so padded target positions
are not explicitly ignored by cross-entropy.
