# Task 1: Train the Spaced Target-Count Sweep

## Context

Five independent runs measure the effect of reducing IRM target blocks while
keeping their placement distributed across GPT-2 depth.

## Prerequisites and Scope Boundaries

- Task 0 must be done and this task explicitly approved. Read `AGENTS.md`,
  `plans/crisis_irm_target_count_ablation.md`, `docs/training_pipeline.md`,
  `docs/checkpoints.md`, `docs/gpt2_crisis_experiment.md`, and
  `docs/crisis_irm_target_count_ablation.md`.
- Use only the `2_spaced`, `4_spaced`, `6_spaced`, `8_spaced`, and `10_spaced`
  configurations under `configs/gpt2_crisis_5_signals_*.yaml`.
- Do not change data, signals, seed, model, loss, optimizer, schedule, target
  sets, or output paths. Do not perform inference or placement analysis.

## Detailed Implementation Description

On the Windows machine, verify that each config has no `irm.checkpoint_path`
and starts from `model.weights_path`. Run each configuration independently
from the repository root, for example:

```powershell
python src/injected_train.py configs/gpt2_crisis_5_signals_2_spaced_layers.yaml
```

Repeat for 4, 6, 8, and 10 spaced targets. Keep full logs and separate output
directories. Verify GPT-2 host parameters remain frozen and optimizer
membership is limited to the IRM. For each completed run, select and load-test
the compatible checkpoint with the lowest exact logged validation loss.
Record target count, trainable parameters, elapsed time, peak accelerator
memory if available, termination, selected checkpoint, and exact validation
metric. A run interrupted or out of memory remains incomplete.

```text
for each spaced configuration in increasing target count:
    assert same base checkpoint and prepared data
    assert only IRM parameters train
    train to normal completion or configured early stopping
    select lowest-exact-validation-loss compatible checkpoint
    load-test and record artifact provenance and resource metrics
```

## Expected Error Behavior

- Missing prepared data or base checkpoint stops the affected run.
- A target-shape mismatch or failed checkpoint load rejects that candidate.
- Non-finite loss, interruption, or missing validation metric leaves the run
  incomplete; do not present partial checkpoints as finished results.
- Do not overwrite another run's directory or reuse its IRM checkpoint.

## Validation Steps and Acceptance Criteria

1. Confirm all five configurations and target lists before training.
2. Confirm the freeze policy and distinct output directories.
3. Verify normal completion or early stopping for all five runs.
4. Load-test each selected checkpoint and record exact metrics and paths.
5. Update `docs/crisis_irm_target_count_ablation.md`, inspect the diff, and leave changes
   unstaged.

Accept only when all five runs have documented, loadable selected checkpoints.
Update `status.md` as required by `AGENTS.md`.
