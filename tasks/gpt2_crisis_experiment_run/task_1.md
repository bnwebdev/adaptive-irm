# Task 1: Train the GPT-2 Five-Signal Crisis IRM

## Context

The prepared adaptive dataset supplies five-value context vectors to an IRM that
reads GPT-2 block 0 and injects signal-conditioned deltas into all 12 blocks.

## Prerequisites and Scope Boundaries

- Task 0 must be done and this task explicitly approved.
- Read `docs/training_pipeline.md`, `docs/checkpoints.md`,
  `docs/model_architecture.md`, and `docs/gpt2_crisis_experiment.md`.
- The base checkpoint and all prepared splits must validate successfully.
- Use the checked-in configuration without `irm.checkpoint_path` for the initial
  run, so training starts from the frozen GPT-2 base checkpoint.
- Do not tune hyperparameters, alter data/signals, run another seed, or perform
  comparison inference.

## Detailed Implementation Description

Construct the configured adaptive IRM bundle and verify that all host GPT-2
parameters are frozen, all injection parameters are trainable, the input width
includes five signal values, and the optimizer contains only IRM parameters.

Run:

```bash
python src/injected_train.py configs/gpt2_crisis_5_signals_all_layers.yaml
```

Monitor until normal epoch completion or configured early stopping. Enumerate
checkpoints attributable to this run, load-test each compatible candidate, and
select the one with the lowest exact recorded validation loss. Record device,
termination, epochs, metrics, freeze verification, and selected path.

```python
validate_prepared_adaptive_data(configuration)
bundle = create_irm_bundle(configuration)
assert bundle.injection.signal_dimension == 5
assert_only_injection_parameters_are_trainable_and_optimized(bundle)
result = run_training(configuration)
require_normal_completion_or_early_stopping(result)
selected = select_lowest_loss_loadable_checkpoint(current_run_checkpoints())
record_training_evidence(selected)
```

## Expected Error Behavior

- Invalid prepared data, signal-dimension mismatch, checkpoint failure, or any
  trainable host parameter stops the run before it is accepted.
- Out-of-memory, interruption, non-finite loss, or abnormal termination remains
  incomplete even when partial artifacts exist.
- Missing/incompatible checkpoints prevent completion; older run artifacts are
  not misidentified as current results.

## Validation Steps and Acceptance Criteria

1. Revalidate prepared data and vector dimension.
2. Verify freeze policy and optimizer membership.
3. Run training to normal completion or early stopping.
4. Inspect logs, validation metrics, predictions, and current-run checkpoints.
5. Load-test candidates and select the exact lowest-loss compatible checkpoint.
6. Update `docs/gpt2_crisis_experiment.md` and inspect the unstaged diff.

The task is accepted only when a normally terminated run has a selected,
loadable five-signal IRM checkpoint and documented evidence. Inference remains
unstarted.
