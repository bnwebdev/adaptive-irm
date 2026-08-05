# Adaptive IRM Fluency Recovery

## Goal

Restore fluent GPT-2 generation without losing adaptive crisis-signal control.
Fix confirmed causal-language-model supervision bugs first, measure injection
magnitude second. Retraining remains a separate experiment run after code fixes.

## Fixed Decisions

- Preserve `datasets/crisis/dataset.csv` and its ordered one-hot signals during
  corrected-objective experiments.
- Treat wildfire-specific `fire` and `evacuation` output as evidence that signal
  conditioning works.
- Fix one concern per task and require explicit approval before every task.
- Do not reuse old validation-loss rankings after supervision fixes.
- Keep base GPT-2 frozen during IRM training.
- Compare variants with identical prompts, signals, seed, and greedy decoding.
- Measure fluency and signal relevance separately.
- Leave new changes unstaged after every task unless staging is requested.

## Execution Flow

```text
fix causal label alignment
  -> mask padded targets
  -> add delta magnitude diagnostics
```

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Correct causal language-model label alignment | Remove manual next-token shifting so Hugging Face performs the only causal shift. |
| 1 | Exclude padded targets from language-model loss | Use `-100` for padded labels and prove padding does not affect loss. |
| 2 | Add IRM delta magnitude diagnostics | Measure delta and hidden-state norms per target layer without changing injection behavior. |

## Completion Criteria

- Every training token receives exactly one causal shift.
- Padded targets do not contribute to training or validation loss.
- Diagnostics report finite per-layer delta-to-hidden norm ratios.
- Training and inference docs describe corrected supervision and diagnostics.
- Retraining and checkpoint selection remain outside this implementation plan.
- Architecture or dataset changes are deferred to a new evidence-backed plan if
  later corrected training does not restore enough fluency.

## Task Files

- [Task 0](../tasks/adaptive_irm_fluency_recovery/task_0.md)
- [Task 1](../tasks/adaptive_irm_fluency_recovery/task_1.md)
- [Task 2](../tasks/adaptive_irm_fluency_recovery/task_2.md)
