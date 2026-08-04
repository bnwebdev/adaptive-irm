# Task 0: Prepare GPT-2 Crisis Assets and Signal-Aware Dataset

## Context

Adaptive training requires the raw crisis CSV to be validated and converted into
three prepared pickle files that keep each row's ordered five-value signal vector
attached to its tokenized text.

## Prerequisites and Scope Boundaries

- This task must be explicitly approved before work begins.
- Read `docs/configuration.md`, `docs/data_pipeline.md`, `docs/checkpoints.md`, and
  `docs/gpt2_crisis_experiment.md`.
- Use only `configs/gpt2_crisis_5_signals_all_layers.yaml` and
  `datasets/crisis/dataset.csv`.
- Create or reuse `default_checkpoints/gpt2.ckpt` and prepare the three dataset
  splits; do not start training or inference.
- Do not change source text, signal values/order, split proportions, tokenizer
  behavior, architecture, or training hyperparameters.

## Detailed Implementation Description

Load the configuration and CSV through the production configuration and dataset
paths. Confirm exactly 41,152 rows, a non-empty `text` field, five binary signal
columns in configured order, and exactly one active signal per row. Confirm each
signal occurs at least 20 times so enabled signal stratification is valid.

Create the base checkpoint only when needed:

```bash
python src/setup.py configs/gpt2_crisis_5_signals_all_layers.yaml
```

Prepare splits through the supported entrypoint:

```bash
python src/tokenize_data.py configs/gpt2_crisis_5_signals_all_layers.yaml
```

Validate the prepared frames, including pairwise-disjoint source indices, full
source coverage, integer token lists, and five-float `Context_Signals` values.
Record actual counts and paths in the experiment document.

Run the portable validator on the execution device after tokenization:

```bash
python src/validate_crisis_dataset.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml
```

```python
configuration = load_experiment_config(configuration_path)
source = load_source_dataset(configuration.data)
validate_text_and_one_hot_signals(source, expected_rows=41152)
create_or_validate_base_checkpoint(configuration.model)
prepared_paths = prepare_data(configuration)
validate_indices_tokens_and_ordered_signals(prepared_paths)
record_preparation_evidence()
```

## Expected Error Behavior

- Missing files/columns, empty text, non-binary or non-finite signals, wrong
  vector dimensions, multi-hot/all-zero rows, or unexpected row counts stop the
  task before prepared output is accepted.
- An invalid existing base checkpoint is reported and not silently overwritten.
- Network failures are reported without claiming setup success.
- Split-integrity or stratification failures prevent completion and are not
  replaced with an unapproved random split.

## Validation Steps and Acceptance Criteria

1. Load the YAML through `load_experiment_config`.
2. Validate 41,152 CSV rows and the exact five-column signal order.
3. Create or load-test the GPT-2 base checkpoint.
4. Run supported tokenization.
5. Validate prepared columns, token types, vector dimensions/ranges, split
   disjointness, full source coverage, and approximate class preservation.
6. Update `docs/gpt2_crisis_experiment.md` with actual evidence.
7. Inspect the diff and leave all changes unstaged.

The task is accepted only when all three prepared files pass these checks and no
training or inference has started.
