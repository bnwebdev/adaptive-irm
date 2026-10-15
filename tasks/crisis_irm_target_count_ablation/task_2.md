# Task 2: Train Six-Target Placement Variants

## Context

Early and late six-target runs reveal whether placement matters at a fixed
target count, using the spaced six-target run from Task 1 as the third case.

## Prerequisites and Scope Boundaries

- Task 1 must be done and this task explicitly approved. Read `AGENTS.md`,
  `plans/crisis_irm_target_count_ablation.md`, `docs/training_pipeline.md`,
  `docs/checkpoints.md`, `docs/gpt2_crisis_experiment.md`, and
  `docs/crisis_irm_target_count_ablation.md`.
- Use only `configs/gpt2_crisis_5_signals_6_early_layers.yaml` and
  `configs/gpt2_crisis_5_signals_6_late_layers.yaml` for new training.
- Keep source block 0 for both runs. The late variant does not inject at block
  0, but still reads it to compute deltas.
- Do not change prepared data, optimization, seed, or inference settings.

## Detailed Implementation Description

On the Windows machine, start both runs independently from
`default_checkpoints/gpt2.ckpt`:

```powershell
python src/injected_train.py configs/gpt2_crisis_5_signals_6_early_layers.yaml
python src/injected_train.py configs/gpt2_crisis_5_signals_6_late_layers.yaml
```

Verify the actual target lists are `0..5` and `6..11`, and that only IRM
parameters train. Select the lowest exact-validation-loss compatible
checkpoint for each completed run and load-test it against its own config.
Record the same provenance and resource measurements as Task 1.

```text
for placement in (early, late):
    verify six configured targets and frozen host
    train from base checkpoint
    require normal completion or configured early stopping
    select and load-test lowest-loss compatible checkpoint
    record metrics, timing, memory, and artifact provenance
```

## Expected Error Behavior

- Invalid target list, incompatible checkpoint, or trainable host parameter
  blocks acceptance.
- Interrupted, out-of-memory, or non-finite runs remain incomplete and must be
  reported as such.
- The spaced-six checkpoint cannot be loaded into these other target maps as
  a substitute, even if tensor shapes match.

## Validation Steps and Acceptance Criteria

1. Confirm source and target blocks in both configs.
2. Verify both runs complete normally or by early stopping.
3. Load-test both selected checkpoints under matching configurations.
4. Record exact validation losses, parameters, durations, memory where
   available, and checkpoint paths in `docs/crisis_irm_target_count_ablation.md`.
5. Inspect the diff and leave changes unstaged.

Accept only when early and late variants each have a documented, loadable
checkpoint. Update `status.md` as required by `AGENTS.md`.
