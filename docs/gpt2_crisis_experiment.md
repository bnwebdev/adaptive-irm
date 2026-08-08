# GPT-2 Five-Signal Crisis Experiment

## Purpose

`configs/gpt2_crisis_5_signals_all_layers.yaml` defines an adaptive IRM
experiment over `datasets/crisis/dataset.csv`. It trains one GPT-2 IRM with five
ordered context signals and injects the learned delta into all 12 GPT-2 blocks.

The signal-vector order is fixed by the configuration and must remain:

```text
[wildfires, cyclones, earthquakes, hurricanes, floods]
```

Each source row is one-hot encoded. Signal-aware splitting is enabled so the
seed-42 train, validation, and test splits approximately preserve each crisis
class while retaining the standard 90/5/5 sizes.

## Configuration Decisions

- GPT-2 base uses `default_checkpoints/gpt2.ckpt` and a 128-token operational
  sequence limit.
- The IRM reads source block `0` and injects into blocks `0` through `11`.
- `signal_dimension: 5` matches the five CSV signal columns exactly.
- Training settings mirror the GPT-2 anger experiment: micro-batch 2, four-step
  gradient accumulation, learning rate `1e-4`, gamma `0.85`, and at most 15
  epochs with early stopping.
- Inference repeats one prompt with each one-hot signal. This holds prompt text
  constant while changing only the requested crisis signal.
- Greedy decoding keeps base/IRM comparison deterministic.

## Run Workflow

From the repository root, prepare the base checkpoint when needed and create the
signal-preserving splits:

```bash
python src/setup.py configs/gpt2_crisis_5_signals_all_layers.yaml
python src/tokenize_data.py configs/gpt2_crisis_5_signals_all_layers.yaml
```

Validate the transferred source before preparation, or validate all generated
splits after preparation:

```bash
python src/validate_crisis_dataset.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  --source-only

python src/validate_crisis_dataset.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml
```

The full validator recomputes deterministic signal-aware split membership from
the source CSV. It verifies the exact prepared columns, row partition, non-empty
integer token lists, five-value vectors, source-to-prepared signal equality, and
per-split crisis counts. It exits nonzero on the first failed invariant and prints
`prepared dataset validation: PASSED` only after all checks succeed.

Train the adaptive IRM:

```bash
python src/injected_train.py configs/gpt2_crisis_5_signals_all_layers.yaml
```

After training, add the selected lowest-validation-loss checkpoint to `irm`:

```yaml
irm:
  checkpoint_path: runs/gpt2_crisis_5_signals_all_layers/checkpoints/<selected>.ckpt
```

Then run deterministic paired inference:

```bash
python src/injected_inference.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  --variant compare
```

Compare mode gives its base branch the same prompt without context signals and
its IRM branch the configured five-value vector. Review whether changing only
the active signal produces crisis-specific language while preserving fluency
and the prompt's requested response focus.

## Dataset Comparison Follow-Up

The comprehensive comparison is specified in
`plans/crisis_dataset_comparison_experiment.md`. Inference supports a CSV dataset
with `question` followed by the five signal columns in the fixed order above.
Paired compare output can be written directly to CSV with columns:

```text
question,base_response,irm_response,wildfires,cyclones,earthquakes,hurricanes,floods
```

Console printing is independently configurable. Response columns contain only
newly generated text, excluding the identical question prefix. The held-out input
CSV is produced by the retained preparation script from saved train/test split
indices and the original TSV; it never recomputes split membership.

The preparation device must contain these exact inputs:

```text
datasets/crisis/target-dataset.tsv
datasets/crisis/tokenized/dataset_train.pkl
datasets/crisis/tokenized/dataset_test.pkl
```

Copy the two prepared pickle files from the completed training run into the paths
derived from the experiment configuration, then run:

```bash
python src/prepare_crisis_comparison_dataset.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  datasets/crisis/target-dataset.tsv \
  datasets/crisis/comparison_input.csv
```

The script maps each saved `Index` position back to `generated_question` and
`crisis_type` in the TSV. It normalizes questions only for comparison by trimming,
collapsing whitespace, and applying Unicode case folding. Test questions found in
training are removed; remaining test questions are deduplicated in saved test
order while their original spelling is preserved. The output schema is:

```text
question,wildfires,cyclones,earthquakes,hurricanes,floods
```

Every output row has exactly one active signal. The command refuses to replace an
existing CSV unless `--force` is supplied and prints raw split sizes, overlap and
duplicate removals, final size, and final per-category counts.

The saved splits supplied from the completed training run passed the full dataset
validator. The retained preparation command produced this audit:

```text
training rows: 37036
test rows: 2058
unique normalized training questions: 30284
removed training-question overlaps: 475
removed duplicate test questions: 2
final rows: 1581
final category counts: {'wildfires': 90, 'cyclones': 163,
  'earthquakes': 219, 'hurricanes': 1088, 'floods': 21}
```

An independent check confirmed all 1,581 normalized output questions are unique,
none occur in the normalized training-question set, every question originates in
the saved test split, and every signal vector is one-hot. The generated input is
stored at `datasets/crisis/comparison_input.csv` for transfer to the inference
device.

## Current Status

Training was completed on the external execution device. Dataset-driven inference
and the retained held-out preparation implementation are available. The exact
saved splits have been validated and the audited held-out comparison input has
been generated. Checkpoint selection and paired comparison output are not recorded
here yet.
