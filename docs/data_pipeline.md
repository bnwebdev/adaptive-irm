# Data Pipeline

## Raw Input and Splitting

`src/tokenize_data.py` can run directly with a YAML path, and it is also called
unconditionally by `src/injected_train.py`. It expects:

```text
{dataset_dir}/{dataset_name}.csv
```

The CSV must contain a `text` column. `data_split` reads only that column, creates
temporary `Index` and `Fake_Label` sequences, and uses scikit-learn
`train_test_split` twice with random seed 42:

```text
all rows
  -> 95% initial train, 5% test
  -> initial train becomes 90% final train, 5% validation
```

It writes `{dataset_name}_{train,test,val}.csv` beneath
`{dataset_dir}/split/`. Pandas includes its default CSV index in those files.

## Tokenization and Saved Mapping

Each split CSV is re-read as strings with empty values preserved. For Hugging Face,
`LlamaTokenizer(..., add_special_tokens=True, padding=False)` produces input IDs.
For SentencePiece, `encode(..., bos=True, eos=True)` produces IDs. The raw `text`
column is dropped and the token list is stored in `Tokenized_Data`.

The output mapping has an implemented naming swap:

```text
tokenized train split      -> tokenized/{name}_train.pkl
tokenized validation split -> tokenized/{name}_test.pkl
tokenized test split       -> tokenized/{name}_val.pkl
```

This is caused by `out_dir_val` using the `_test.pkl` name and `out_dir_test` using
the `_val.pkl` name. `DataModule` later opens `_val.pkl` for validation and
`_test.pkl` for testing, so validation consumes the original test split and testing
consumes the original validation split. This documentation records the current
behavior; it does not correct it.

## Dataset Items and Batching

`src/lightning/dataset.py:DataSet` reads a pickle and assumes the token list is the
second DataFrame column (`iloc[1]`). The maximum sequence length is
`model_config["max_position_embeddings"]`, which is 128 in the checked-in
configuration.

For a token list no longer than the maximum, the implementation appends EOS and
returns the original-length prefix as `x` and the one-position-shifted prefix as
`y_true`. For a longer list, both are truncated to maximum length, with `y_true`
starting at the second token.

`pad_to_longest` is named dynamically but always pads every batch to the configured
maximum. Inputs and targets use the tokenizer pad ID. The attention mask contains
one through each input's length and zero afterward. It returns integer input and
target tensors plus a floating-point mask:

```text
(padded_input_ids, attention_mask, padded_shifted_labels)
```

The training loader shuffles; validation and test loaders do not. All use
`batch_size`, `num_workers`, `pin_memory=True`, and the dataset collator.

One additional interaction is important: the injected causal model's loss performs
the standard logits/labels shift even though `DataSet` has already shifted
`y_true`. Padding labels are the pad token ID rather than `-100`, so padded target
positions are not explicitly ignored by cross-entropy.
