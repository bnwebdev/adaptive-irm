# Crisis IRM Target-Count Ablation

## Goal

Find how many GPT-2 transformer blocks need adaptive IRM deltas on the existing
five-signal crisis task. Compare 2, 4, 6, 8, and 10 spaced targets with the
12-target baseline. At six targets, compare early, late, and spaced placement.
Training and evaluation are intended for the Windows execution machine.

## Prepared Inputs

- The seven sweep configurations are in `configs/gpt2_crisis_5_signals_*.yaml`;
  their exact names and target blocks are in `docs/gpt2_crisis_experiment.md`.
- `configs/gpt2_crisis_5_signals_all_layers.yaml` is the 12-target baseline.
- Two five-target configurations are optional context, outside the primary sweep.
- All configurations use `datasets/crisis/dataset.csv`, five signals in the
  fixed order, seed 42, source block 0, and the same training settings.
- `datasets/crisis/comparison_input.csv` is the one-hot held-out input.
- `datasets/crisis/multi_signal_edge_input.csv` and its manifest provide the
  established balanced 100-question, 32-condition semantic-steering panel.
- Each reduced-target configuration has a distinct run directory and output CSV.

## Experimental Rules

- Treat target blocks as IRM injection sites, not GPT-2 attention heads.
- Use the same prepared train/validation/test split for every run; validate its
  provenance on the Windows machine before training.
- Start each training run from the same frozen GPT-2 base checkpoint. Do not
  initialize one target-count variant from another variant's IRM checkpoint.
- Preserve model, data, signal order, seed, loss implementation, optimizer,
  training schedule, and inference input. Target layers are the controlled
  variable; run-specific output paths prevent artifact collisions.
- Verify the 12-target checkpoint's code, data, and training-objective provenance.
  If it differs materially from these runs, retrain the 12-target baseline with
  the same code and data before drawing quality comparisons.
- Select each checkpoint by the exact lowest recorded compatible validation
  loss from its completed run. A rounded loss embedded in a filename is
  insufficient to rank ties.
- Reproduce the existing semantic-steering evaluation on the same 100 questions
  and all 32 binary signal vectors for every variant. Use the same
  Qwen3-Embedding-0.6B model and five short-label crisis centers as the prior
  study, with exact model and anchor provenance recorded. There are 500
  one-signal and 1,000 two-signal conditions per variant, not samples of 500
  and 1,000 different questions.
- Define signal-specific effect for crisis center `j` as cosine similarity of
  the IRM response under a signal vector minus similarity of the same variant's
  zero-signal IRM response for the same question. Primary selective steering
  is mean active-center gain minus mean inactive-center gain, aggregated by
  question. Show the one-signal result and the cardinality curve; compare each
  reduced-target variant with the compatible 12-target run on paired questions.
- Report validation loss and held-out response quality by signal. Also report
  trainable parameter count, run time, and peak accelerator memory where
  measurable. Do not claim that fewer targets preserve quality from loss alone.
- Record repository commit, config path, dataset and checkpoint provenance,
  execution device, commands, termination, and output artifact paths.
- Update `docs/crisis_irm_target_count_ablation.md` after every task. Preserve
  full paired-response CSVs, row-level embedding/cosine results, checksums,
  aggregation code revision, and summary tables so every optimization-article
  claim can be traced back to source rows. Record a durable location and
  retrieval method for artifacts too large to keep in this repository.

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Verify Windows assets and baseline comparability | Validate inputs and establish a compatible 12-target reference. |
| 1 | Train the spaced target-count sweep | Train independent 2-, 4-, 6-, 8-, and 10-target runs. |
| 2 | Train six-target placement variants | Train early and late six-target runs for comparison with spaced six. |
| 3 | Run matched held-out comparisons | Generate and validate paired responses on the established 3,200-condition panel for every completed variant. |
| 4 | Analyze and document the ablation | Reproduce semantic-steering metrics, compare quality and cost, and record limitations and findings. |

Work on one approved task at a time. Tasks remain `[TODO]` until explicitly
approved under `AGENTS.md`.

## Completion Criteria

- All required runs and the compatible baseline terminate normally or through
  configured early stopping and have selected, loadable checkpoints.
- Every run uses the same data split and 3,200-row evaluation panel with no
  output overlap.
- The seven reduced-target variants have complete, validated panel CSVs and
  auditable response-to-center similarity results.
- `docs/crisis_irm_target_count_ablation.md` contains complete provenance,
  links to all raw and row-level artifacts, methods, results, costs, limitations,
  and a qualified conclusion about the smallest acceptable target count.
- Any missing or failed run is identified explicitly rather than counted as a
  completed comparison.

## Task Files

- [Task 0](../tasks/crisis_irm_target_count_ablation/task_0.md)
- [Task 1](../tasks/crisis_irm_target_count_ablation/task_1.md)
- [Task 2](../tasks/crisis_irm_target_count_ablation/task_2.md)
- [Task 3](../tasks/crisis_irm_target_count_ablation/task_3.md)
- [Task 4](../tasks/crisis_irm_target_count_ablation/task_4.md)
