# Task 0: Verify Windows Assets and Baseline Comparability

## Context

The target-count sweep needs one trustworthy 12-target reference and identical
prepared data on the Windows training machine.

## Prerequisites and Scope Boundaries

- This task requires explicit approval. Read `AGENTS.md`,
  `plans/crisis_irm_target_count_ablation.md`, `docs/configuration.md`,
  `docs/data_pipeline.md`, `docs/training_pipeline.md`, `docs/checkpoints.md`,
  `docs/gpt2_crisis_experiment.md`, and
  `docs/crisis_irm_target_count_ablation.md`.
- Work on the Windows execution machine with this repository and the approved
  dataset and base checkpoint. Do not run reduced-target training or inference.
- Do not alter source data, split membership, signal order, or hyperparameters.

## Detailed Implementation Description

Load all seven reduced-target configurations and the baseline through
`load_experiment_config`. Confirm that model, data, training, inference, and
runtime settings match; only target layers and output paths may differ. Verify
`default_checkpoints/gpt2.ckpt`, the raw crisis dataset, all three tokenized
  splits, `datasets/crisis/comparison_input.csv`, the 3,200-row
  `datasets/crisis/multi_signal_edge_input.csv`, and its manifest. Confirm the
  panel contains 100 unique questions, 20 per source crisis, with all 32 binary
  signal conditions per question. Run the existing crisis
dataset validator on the execution machine:

```powershell
python src/validate_crisis_dataset.py configs/gpt2_crisis_5_signals_all_layers.yaml
```

Inspect the existing 12-target checkpoint and its training evidence. Record
the exact code commit, prepared-data provenance, objective implementation,
config, and selected checkpoint. If those cannot establish comparability,
train the baseline afresh from the same base checkpoint with the checked-in
all-layer config; select a loadable lowest-validation-loss checkpoint.

```text
load and compare configurations
validate base checkpoint, prepared splits, and held-out input
inspect baseline run provenance
if baseline is materially incompatible or unverifiable:
    train a new all-layer baseline from the same base checkpoint
record exact selected checkpoint and evidence
```

## Expected Error Behavior

- Missing or invalid data, incompatible checkpoints, or config drift blocks
  acceptance; do not silently rebuild a different split.
- A historical baseline with unknown or mismatched training objective cannot
  serve as the quality reference. A failed retraining remains incomplete.
- Never invent a checkpoint path from a rounded filename or prior report.

## Validation Steps and Acceptance Criteria

1. Confirm all seven configs load and differ from baseline only as specified.
2. Validate all three prepared splits and the fixed five-signal order.
3. Validate panel row count, condition coverage, question identity, and
   manifest correspondence.
4. Load-test the base and selected baseline checkpoints.
5. Record baseline comparability evidence, commit, paths, and checksums in
   `docs/crisis_irm_target_count_ablation.md`.
6. Inspect the task-scoped diff and leave changes unstaged.

Accept only with a validated dataset and a loadable, provenance-backed
12-target baseline. Update `status.md` as required by `AGENTS.md`.
