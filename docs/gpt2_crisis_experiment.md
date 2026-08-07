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
CSV will be produced in the next approved task from saved train/test split indices
and the original TSV; no evaluation rows are created as part of the inference
feature task.

## Current Status

The experiment configuration, execution plan, and portable Task 0 dataset
validator are prepared. Dataset splitting, training, checkpoint selection, and
paired inference have not been run for this experiment.
