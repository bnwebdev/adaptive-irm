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
- Comparison inference reads the audited held-out questions and their one-hot
  signals from `datasets/crisis/comparison_input.csv`.
- Greedy decoding keeps base/IRM comparison deterministic.

## Target-Count Ablation Configurations

Execution and reporting are tracked in
`plans/crisis_irm_target_count_ablation.md` and its task files. Those tasks
remain unstarted pending approval under `AGENTS.md`.
The dedicated `docs/crisis_irm_target_count_ablation.md` record will retain
provenance, raw and row-level artifact locations, metrics, and article-ready
findings as each task is completed.

The optimization sweep uses 2, 4, 6, 8, and 10 targets against the existing
12-target baseline. The main sweep spaces target blocks across GPT-2's depth,
including both endpoints. At six targets, two more variants isolate placement:
the first six blocks and the last six blocks. Source block 0 stays fixed even
when it is not a target.

| Configuration suffix after `gpt2_crisis_5_signals_` | Target GPT-2 blocks |
| --- | --- |
| `2_spaced_layers.yaml` | `0, 11` |
| `4_spaced_layers.yaml` | `0, 4, 7, 11` |
| `6_spaced_layers.yaml` | `0, 2, 4, 7, 9, 11` |
| `6_early_layers.yaml` | `0, 1, 2, 3, 4, 5` |
| `6_late_layers.yaml` | `6, 7, 8, 9, 10, 11` |
| `8_spaced_layers.yaml` | `0, 2, 3, 5, 6, 8, 9, 11` |
| `10_spaced_layers.yaml` | `0, 1, 2, 4, 5, 6, 7, 9, 10, 11` |
| `all_layers.yaml` (existing baseline) | `0` through `11` |

The previously prepared `5_spaced_layers.yaml` and `5_upper_layers.yaml`
remain available as optional intermediate points. Each filename in the table
is under `configs/`. An *insert* means one transformer block receiving an IRM
delta; these configs do not change GPT-2's 12 attention heads per block.

All variants reuse the five-signal dataset, source layer, model checkpoint,
seed, optimization settings, held-out comparison input, and prepared
`datasets/crisis/tokenized/` splits. Only `irm.target_layers` and per-run output
paths differ. Each variant has its own checkpoint directory and inference CSV.
Train each variant independently from the same base checkpoint, for example:

```bash
python src/injected_train.py configs/gpt2_crisis_5_signals_6_spaced_layers.yaml
```

For the primary semantic-steering evaluation, create a run-specific evaluation
copy of each config with its chosen `irm.checkpoint_path`, the existing
`datasets/crisis/multi_signal_edge_input.csv` panel as `inference.dataset_path`,
and a unique panel output file. This repeats the prior 100-question by
32-condition experiment for each target set. Its 500 one-signal and 1,000
two-signal rows represent combinations on the same 100 questions. Compare
cosine similarity to the five fixed crisis centers, using each variant's
zero-signal IRM response as the signal-specific reference. The plan and tasks
define the exact metric and artifact checks. Check fluency and response
relevance separately; cosine similarity alone does not establish quality.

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

For the comprehensive comparison run, add the selected lowest-validation-loss
checkpoint to `irm` on the execution device while preserving the rest of the
checked-in settings:

```yaml
irm:
  checkpoint_path: runs/gpt2_crisis_5_signals_all_layers_v2/checkpoints/<selected>.ckpt
```

Then run deterministic paired inference from the repository root:

```bash
python src/injected_inference.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  --variant compare
```

Do not replace the configured dataset path, signal-column order, generation
settings, or output path. Compare mode gives the base branch each question
without context signals and the IRM branch the same question with its saved
five-value vector. Greedy decoding generates at most 32 new tokens per branch.
Generated response printing is disabled for the full run. Operational messages
still report the start, device, each branch's progress every 200 requests, branch
completion, and successful file write. The complete paired result is written to
`datasets/crisis/comparison_output.csv` with this exact schema:

```text
question,base_response,irm_response,wildfires,cyclones,earthquakes,hurricanes,floods
```

Response line breaks are normalized to spaces in the stored artifact. This does
not alter response wording, but ensures that each of the 1,581 logical records is
also one physical CSV line for reliable GitHub preview and downstream exchange.
CSV records use LF endings to avoid Git whitespace warnings.

The checked-in configuration and input passed the pre-run structural check: all
1,581 rows load in saved order with the five configured signal columns. With the
GPT-2 tokenizer, the longest question is 21 tokens; the 128-token operational
limit leaves 96 tokens available for a prompt after reserving the configured 32
new tokens, so no prepared row exceeds the generation boundary.

The command does not print each of the 3,162 generated responses. Base progress
reaches 1,581 before the IRM branch begins and reports its own progress. The output
CSV is written after all 1,581 base/IRM pairs finish, so an interrupted run must be
restarted and must not be represented by a manually assembled partial file.

After the command succeeds, verify that the file exists and commit it on the
execution device so it can be pulled back into this checkout. Do not reorder,
deduplicate, or partially regenerate its rows. Task 2 remains in progress until
the returned artifact is validated against the checked-in input.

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

## Multi-Signal Edge-Case Dataset

The edge-case follow-up reuses the audited comparison input and applies all
`2^5 = 32` binary vectors to the same balanced panel. It does not retrain the IRM
or alter the source comparison artifact. Prepare the inference input and its
separate analysis manifest with:

```bash
PYTHONPATH=src python src/prepare_multi_signal_crisis_dataset.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  datasets/crisis/comparison_input.csv \
  datasets/crisis/multi_signal_edge_input.csv \
  datasets/crisis/multi_signal_edge_manifest.csv \
  --seed 42
```

The seed-42 preparation selected exactly 20 unique questions for each original
crisis label and assigned every question to every condition. The resulting input
and manifest each contain 3,200 data rows: 100 rows per condition and 32 rows per
question. Unique conditions by active-signal count are exactly
`{0: 1, 1: 5, 2: 10, 3: 10, 4: 5, 5: 1}`. The inference CSV retains the required
`question` plus five-signal schema. The manifest adds stable question and
condition identifiers, original crisis, condition family, ordered active-signal
names, active count, and whether the condition includes the original crisis.

Artifact provenance for the checked-in seed-42 preparation is:

```text
comparison_input.csv SHA-256:
  c54b8e6427918c30e9a493b6fa0febb83b4baff6f0bb39b802a57aa4e684f5e9
multi_signal_edge_input.csv SHA-256:
  d9ca6221beeeb4ef6c6bdfaf2dda12fb2134548173378a60059b4b4733849c58
multi_signal_edge_manifest.csv SHA-256:
  0582bdf0b8f611fd4b46610b0b449b0c81a54578fda9e64a7c1469cb8220ea49
```

The balanced design deliberately uses 20 of only 21 available held-out flood
questions. It improves paired comparisons across source labels but does not make
the source corpus representative. Signal cardinality and binary-vector norm also
increase together, so later results cannot identify their effects separately.

## Multi-Signal Edge-Case Inference Configuration

`configs/gpt2_crisis_multi_signal_edge_inference.yaml` is derived from the crisis
training configuration. It preserves the GPT-2 profile and base checkpoint, the
128-token operational limit, five-signal order, source and target layers, IRM
size, data and training settings, greedy 32-token generation, runtime seed, and
disabled response printing. Only these experiment-isolation values differ:

```text
input:           datasets/crisis/multi_signal_edge_input.csv
output:          datasets/crisis/multi_signal_edge_output.csv
run directory:   runs/gpt2_crisis_multi_signal_edge_inference
experiment name: gpt2_crisis_multi_signal_edge_inference
```

The configuration loads through the standard configuration path, and the
production inference CSV reader loads all 3,200 requests in saved order. The
Task 0 artifact validation already establishes exact input/manifest
correspondence. The GPT-2 tokenizer reports a maximum of 16 prompt tokens and 48
total prompt-plus-generation tokens, below the configured 128-token limit. No
experiment-specific inference implementation or validator is required.

The checked-in edge configuration deliberately omits `irm.checkpoint_path`
because the trained checkpoint is device-local. The external run used the model,
IRM architecture, and generation settings from
`configs/gpt2_crisis_5_signals_all_layers.yaml`, with the prepared multi-signal
dataset and isolated output path supplied by the edge configuration. The exact
checkpoint filename was not retained and must not be reconstructed or invented
after the fact. This is a reproducibility limitation; future runs must record the
checkpoint path and checksum before generation.

On an execution device, configure the selected crisis checkpoint in this form:

```yaml
irm:
  checkpoint_path: runs/gpt2_crisis_5_signals_all_layers_v2/checkpoints/<selected>.ckpt
```

Then execute the paired comparison through the standard production entrypoint.
It validates the configured dataset through the shared CSV reader, loads the
base and IRM checkpoints through `CheckpointIO`, and fails before generation if
the checkpoint is missing or incompatible:

```bash
python src/injected_inference.py \
  configs/gpt2_crisis_multi_signal_edge_inference.yaml \
  --variant compare
```

The run must write exactly 3,200 rows to
`datasets/crisis/multi_signal_edge_output.csv`. It must not reuse or overwrite
`comparison_input.csv` or `comparison_output.csv`.

The reported execution environment was an NVIDIA GeForce RTX 3060 with 12 GB of
graphics memory. Training ran for 14 epochs at approximately 30 minutes per epoch,
or roughly seven hours total. Paired inference over 3,200 rows took approximately
20 minutes. Successful completion of the full output demonstrates that the
device-local checkpoint was compatible with the preserved five-signal IRM
architecture, although its exact filename is unavailable.

## Current Status

Training was completed on the external execution device. Dataset-driven inference
and the retained held-out preparation implementation are available. The exact
saved splits have been validated and the audited held-out comparison input has
been generated. The comparison configuration now consumes that input, disables
verbose console emission, and targets a Git-trackable paired output CSV. The
selected IRM checkpoint path must still be added on any new execution device. The
one-hot paired output has not been validated yet. The isolated multi-signal
configuration passed local configuration/input checks, and its complete output
has returned for artifact validation. The exact checkpoint filename was not
retained for that run.
