# Crisis Dataset Comparison Experiment

## Goal

Run deterministic paired inference for GPT-2 base and the trained five-signal
crisis IRM over questions that were not used for training, persist a reviewable
CSV artifact, and retain the inputs and notes needed for downstream semantic
similarity analysis in a separate repository.

This is a follow-up to `plans/gpt2_crisis_experiment_run.md`. It replaces that
plan's small fixed-prompt comparison as the comprehensive evaluation workflow;
it does not repeat dataset preparation or model training.

## Fixed Decisions

- Preserve configured `inference.prompts` and `inference.requests` for existing
  experiments. Add a dataset path as a third mutually exclusive inference input.
- An inference input CSV contains a required `question` column. When
  `irm.signal_dimension` is positive, it also contains the exact ordered columns
  named by `data.signal_columns`; a zero-signal experiment requires no signal
  columns.
- Add explicit output controls for console emission and an optional CSV path.
  Reject configurations that disable console output without selecting a file.
- Compare-mode CSV output contains `question`, `base_response`, `irm_response`,
  followed by the configured signal columns in their configured order.
- Continue using the same prompt, generation settings, model profile, and base
  weights for both comparison branches.
- Build evaluation candidates only from the saved test-split indices. Remove any
  normalized question found in the saved training split, then deduplicate the
  remaining questions. Do not recompute split membership.
- Normalize questions only for membership comparison: strip leading/trailing
  whitespace, collapse internal whitespace, and apply Unicode-aware case folding.
  Preserve the original question text in the produced inference CSV.
- Keep the one-time crisis dataset preparation script in repository history and
  document its provenance and command.
- Treat the externally generated comparison CSV as an experiment artifact. Task
  2 remains incomplete until the artifact is returned from the execution device
  and validated locally.
- Perform semantic-similarity analysis in the other repository. This repository
  records the intended method and later records the supplied results without
  implementing the external analysis.

## Execution Flow

```text
add CSV inference input and output contracts
  -> prepare unique held-out crisis questions from saved split indices
  -> run paired inference on the execution device and return output CSV
  -> analyze category-level semantic changes externally and record results
```

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Add dataset-driven inference and CSV output | Extend validated inference configuration and paired inference orchestration with CSV input and controlled console/file output. |
| 1 | Prepare the held-out crisis inference dataset | Add and run a retained one-time script that maps saved split indices to the original TSV and removes training-question overlap. |
| 2 | Run and import the paired crisis inference artifact | Execute comparison inference on the other device, return the result through GitHub, and validate the complete CSV locally. |
| 3 | Record external semantic-similarity comparison | Preserve the category-level analysis recipe and record the user-provided aggregate results. |

## Completion Criteria

- Existing prompt/request inference remains supported and tested.
- CSV input validation derives signal-column requirements from the configured
  signal dimension and `data.signal_columns`.
- Console output can be enabled or disabled, CSV output is optional, and at least
  one output destination is required.
- The retained preparation script uses saved train/test indices, produces only
  questions absent from normalized training questions, and preserves ordered
  one-hot signal columns.
- The returned comparison CSV contains exactly one paired base/IRM result per
  prepared input row with no missing or reordered values.
- The experiment documentation records commands, paths, row counts, checkpoint,
  configuration, limitations, and the externally supplied semantic-similarity
  result.
- Every implementation task includes its focused validation and documentation
  update, and all changes remain unstaged unless explicitly requested otherwise.

## Task Files

- [Task 0](../tasks/crisis_dataset_comparison_experiment/task_0.md)
- [Task 1](../tasks/crisis_dataset_comparison_experiment/task_1.md)
- [Task 2](../tasks/crisis_dataset_comparison_experiment/task_2.md)
- [Task 3](../tasks/crisis_dataset_comparison_experiment/task_3.md)
