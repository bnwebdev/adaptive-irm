# Task 1: Train the GPT-2 Anger IRM

## Context

With a valid base checkpoint and prepared dataset, the configured experiment can
train a five-layer IRM from GPT-2 block 0 and inject its deltas into all 12 GPT-2
blocks. The host GPT-2 parameters must remain frozen throughout the run.

This task performs one configured training run and selects its best usable
checkpoint. It does not yet run qualitative inference.

## Prerequisites

- Task 0 is complete and Task 1 is explicitly approved.
- Read `docs/training_pipeline.md`, `docs/checkpoints.md`,
  `docs/model_architecture.md`, and `docs/gpt2_anger_experiment.md`.
- `default_checkpoints/gpt2.ckpt` must load successfully.
- All three prepared dataset files must pass `validate_prepared_data`.
- Confirm that `irm.checkpoint_path` is absent before the initial run so training
  initializes from the frozen GPT-2 base checkpoint.

## Scope Boundaries

- Use `configs/gpt2_anger_60k_all_layers.yaml` and its existing hyperparameters.
- Run on the single device selected by `runtime.accelerator: auto`.
- Train only parameters exposed by the IRM `InjectionHandle`.
- Allow training to end after 15 epochs or configured early stopping.
- Do not tune hyperparameters, alter the dataset, change the model architecture,
  or run a second seed.
- Do not claim alignment success from training loss alone.
- Do not run base/IRM comparison inference in this task.

## Detailed Implementation Description

Before the long-running command, construct the configured IRM bundle, apply
`IRMFreezePolicy`, and verify that every base-language-model parameter is frozen,
every injection-handle parameter is trainable, and the optimizer contains only
the injection-handle parameters.

Start training with:

```bash
python src/injected_train.py configs/gpt2_anger_60k_all_layers.yaml
```

Monitor the process until it terminates normally through epoch completion or
early stopping. Preserve logs, validation predictions, and checkpoints under:

```text
runs/gpt2_anger_60k_all_layers/
```

After termination, enumerate checkpoints created by this run. Read their
recorded epoch and validation-loss information and test-load candidate state
dictionaries into a matching GPT-2 IRM bundle through `CheckpointIO`. Select the
compatible completed-run checkpoint with the lowest validation loss. If file
name rounding makes the ordering ambiguous, use the checkpoint metadata or
logged metric value rather than the rounded file name alone.

Record the accelerator/device, termination reason, completed epochs, available
validation metrics, selected checkpoint, and freeze-policy verification in
`docs/gpt2_anger_experiment.md`.

Operational control flow:

```python
validate_prepared_data(configuration.data)
bundle = create_matching_gpt2_irm_bundle(configuration)
assert_only_injection_parameters_are_trainable(bundle)

training_result = run_supported_training_entrypoint(configuration_path)
require_normal_completion_or_early_stopping(training_result)

candidates = checkpoints_created_by_this_run()
loadable_candidates = [
    checkpoint
    for checkpoint in candidates
    if checkpoint_io_can_load_matching_irm_bundle(checkpoint)
]
selected_checkpoint = minimum_validation_loss(loadable_candidates)
record_training_evidence(selected_checkpoint)
```

No new production interface is introduced by this task.

## Expected Error Behavior

- Missing or invalid prepared data stops training before model construction.
- A failure to load the base checkpoint stops the task before accepting a run.
- Any trainable base-model parameter or omitted IRM parameter fails the preflight
  and prevents training.
- Out-of-memory, device, dependency, interruption, or non-finite-loss failures
  are reported as incomplete; no checkpoint is presented as the completed run's
  best checkpoint.
- A missing, malformed, or incompatible output checkpoint prevents task
  completion even if the process produced logs.
- Existing run artifacts are not deleted. If they could be confused with the
  current run, identify the current run's files by timestamps/log version and
  report the distinction.

## Validation Steps

1. Re-run prepared-data validation.
2. Verify the base checkpoint and matching GPT-2 IRM bundle initialize.
3. Verify only injection-handle parameters are trainable and optimized.
4. Run the supported training command to normal epoch completion or early
   stopping.
5. Inspect CSV/TensorBoard logs and validation predictions when enabled.
6. Enumerate checkpoints attributable to this run.
7. Load each selection candidate into a matching IRM bundle through
   `CheckpointIO`.
8. Select the loadable candidate with the lowest exact recorded validation loss.
9. Update `docs/gpt2_anger_experiment.md` with actual training evidence and the
   selected checkpoint.
10. Inspect the unstaged diff and confirm repository edits remain within this
    task.

## Acceptance Criteria

- The run ends normally through configured completion or early stopping.
- GPT-2 remains frozen and only IRM parameters are optimized.
- At least one compatible trained IRM checkpoint is available.
- The lowest-validation-loss compatible checkpoint from this run is selected
  using recorded metrics.
- Training evidence and limitations are synchronized in the experiment
  documentation.
- No comparison inference has run.
- The task's repository changes remain unstaged.
