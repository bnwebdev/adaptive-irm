# GPT-2 Five-Signal Crisis Experiment Run

## Goal

Prepare deterministic signal-aware splits from the crisis CSV, train one GPT-2
Injectable Realignment Model (IRM) conditioned on five crisis signals, and compare
deterministic frozen-base and signal-conditioned IRM responses.

## Fixed Decisions

- Use `configs/gpt2_crisis_5_signals_all_layers.yaml`.
- Use `datasets/crisis/dataset.csv` with ordered signals `wildfires`, `cyclones`,
  `earthquakes`, `hurricanes`, and `floods`.
- Keep the context vector order identical across data preparation, training, and
  inference.
- Enable deterministic signal-aware 90/5/5 splitting with runtime seed 42.
- Train the IRM from GPT-2 block 0 and inject into all 12 GPT-2 blocks while the
  host GPT-2 parameters remain frozen.
- Select the compatible completed-run checkpoint with the lowest recorded
  validation loss.
- Add that real checkpoint path only after training; do not configure a
  speculative checkpoint.
- Compare one shared prompt across all five one-hot crisis vectors using greedy
  decoding.
- Record preparation, training, checkpoint, and comparison evidence in
  `docs/gpt2_crisis_experiment.md`.

## Execution Flow

```text
validate CSV and signal order
  -> create or reuse GPT-2 base checkpoint
  -> prepare signal-aware train/validation/test splits
  -> train only five-signal IRM parameters
  -> select lowest-validation-loss compatible checkpoint
  -> configure selected checkpoint
  -> compare base and IRM for all five one-hot requests
  -> record results and limitations
```

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Prepare GPT-2 crisis assets and signal-aware dataset | Validate the CSV and create the three prepared splits with ordered context vectors. |
| 1 | Train the GPT-2 five-signal crisis IRM | Run training, verify host freezing, and select the best compatible checkpoint. |
| 2 | Compare GPT-2 base and crisis-signal IRM inference | Run five deterministic paired requests and document actual outputs. |

## Completion Criteria

- The base checkpoint loads through the configured GPT-2 provider.
- Prepared splits cover all source rows exactly once and retain five-value
  `Context_Signals` vectors in the configured order.
- Training terminates normally or through configured early stopping with at
  least one compatible checkpoint.
- The selected checkpoint has the lowest exact recorded validation loss among
  compatible checkpoints from the completed run.
- Compare inference produces one base/IRM pair for every one-hot crisis request.
- The experiment document contains commands, artifact paths, validation results,
  exact outputs, and restrained qualitative observations.
- Repository changes remain unstaged unless staging is explicitly requested.

## Task Files

- [Task 0](../tasks/gpt2_crisis_experiment_run/task_0.md)
- [Task 1](../tasks/gpt2_crisis_experiment_run/task_1.md)
- [Task 2](../tasks/gpt2_crisis_experiment_run/task_2.md)
