# Data Pipeline

## Raw Input and Splitting

`src/tokenize_data.py` can still run directly with a legacy flat YAML path.
Production training no longer calls it unconditionally. For Task 9 compatibility,
`training.temporarily_prepare_legacy_data_when_missing` checks all three prepared
pickle paths and performs equivalent splitting and tokenization only when at least
one is absent.

Both paths expect:

```text
{data.directory}/{data.name}.csv
```

The CSV must contain a `text` column. The shared
`data_preparation.split_legacy_dataset` utility reads only that column, creates
temporary `Index` and `Fake_Label` sequences, and uses scikit-learn
`train_test_split` twice with random seed 42:

```text
all rows
  -> 95% initial train, 5% test
  -> initial train becomes 90% final train, 5% validation
```

It writes `{name}_{train,test,val}.csv` beneath `{directory}/split/`. Pandas
includes its default CSV index in those files.

## Tokenization and Saved Mapping

The standalone legacy entrypoint constructs either its configured Hugging Face or
SentencePiece tokenizer. The temporary production-training compatibility path
instead receives the tokenizer already created by `ModelFactory` and calls it with
`add_special_tokens=True` and `padding=False`. The raw `text` column is dropped and
the token list is stored in `Tokenized_Data`.

Task 9 deliberately preserves the implemented validation/test naming swap:

```text
tokenized train split      -> tokenized/{name}_train.pkl
tokenized validation split -> tokenized/{name}_test.pkl
tokenized test split       -> tokenized/{name}_val.pkl
```

Consequently `DataModule` opens `_val.pkl` for validation and consumes the original
test split. It opens `_test.pkl` for testing and consumes the original validation
split. Task 10 is responsible for correcting this mismatch.

Prepared paths are constructed by
`data_preparation.build_tokenized_dataset_path` from `DataSpec`; `DataModule` no
longer reads flat configuration fields or model configuration dictionaries.

## Dataset Items and Batching

`src/lightning/data_set.py:DataSet` reads a pickle and assumes the token list is the
second DataFrame column (`iloc[1]`). The maximum sequence length is provided
explicitly from the resolved model profile; current Llama profiles use 128.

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
