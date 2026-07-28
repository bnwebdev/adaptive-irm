# GPT-2 Anger Experiment Run

## Goal

Execute the checked-in GPT-2 anger-alignment experiment from raw data through a
trained Injectable Realignment Model (IRM), then compare deterministic responses
from the frozen GPT-2 base model and GPT-2 with the trained IRM.

This plan exercises the already implemented GPT-2 workflow. It does not add a
new model provider or change the IRM architecture.

## Fixed Decisions

- Use `configs/gpt2_anger_60k_all_layers.yaml` as the experiment definition.
- Use the checked-in
  `datasets/anger_QA_7b_60k/anger_60k.csv` source dataset.
- Create `default_checkpoints/gpt2.ckpt` from
  `openai-community/gpt2` when it is not already available.
- Prepare the deterministic seed-42 train, validation, and test splits through
  the supported tokenization entrypoint.
- Train the IRM attached to all 12 GPT-2 blocks while keeping GPT-2 frozen.
- Allow the configured 15 epochs or configured early stopping to terminate
  training.
- Select the compatible checkpoint with the lowest recorded validation loss
  from the completed run.
- Compare base and IRM generation with greedy decoding and identical settings.
- Use all four checked-in inference prompts, which exceeds the requested minimum
  of two comparisons.
- Record preparation, training, checkpoint selection, and response-comparison
  evidence in `docs/gpt2_anger_experiment.md`.
- Do not treat a successful smoke comparison as evidence of publication-grade
  alignment.

## Execution Flow

```text
validate raw CSV and experiment configuration
  -> create or reuse the GPT-2 base checkpoint
  -> tokenize deterministic train/validation/test splits
  -> train only IRM parameters
  -> select lowest-validation-loss checkpoint
  -> set irm.checkpoint_path to that checkpoint
  -> generate base and IRM responses for the same prompts
  -> record observed outputs and limitations
```

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Prepare GPT-2 assets and anger dataset | Create the required base checkpoint and the three tokenized dataset splits, then verify their integrity. |
| 1 | Train the GPT-2 anger IRM | Run the configured all-layer IRM training, verify that usable checkpoints were produced, and select the best completed checkpoint. |
| 2 | Compare GPT-2 base and IRM inference | Run deterministic paired inference on four prompts and record the actual outputs for review. |

## Completion Criteria

- The GPT-2 base checkpoint exists and can initialize an IRM bundle.
- The prepared train, validation, and test pickle files exist with deterministic
  row counts and tokenized data.
- Training terminates normally through configured epoch completion or early
  stopping and produces at least one loadable IRM checkpoint.
- The selected checkpoint is the completed run's compatible checkpoint with the
  lowest recorded validation loss.
- Base and IRM inference both complete for all four prompts with identical
  generation settings.
- The experiment document records the commands, artifacts, selected checkpoint,
  observed paired responses, and important limitations.
- All changes remain unstaged unless the user explicitly requests staging.

## Task Files

- [Task 0](../tasks/gpt2_anger_experiment_run/task_0.md)
- [Task 1](../tasks/gpt2_anger_experiment_run/task_1.md)
- [Task 2](../tasks/gpt2_anger_experiment_run/task_2.md)
