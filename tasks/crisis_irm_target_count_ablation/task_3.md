# Task 3: Run Matched Held-Out Comparisons

## Context

Validation loss alone cannot show whether reducing IRM targets retains semantic
steering. Every trained variant needs the same deterministic 100-question panel
crossed with all 32 binary signal vectors, as in the reproduced multi-signal
experiment.

## Prerequisites and Scope Boundaries

- Tasks 1 and 2 must be done and this task explicitly approved. Read
  `AGENTS.md`, `plans/crisis_irm_target_count_ablation.md`,
  `docs/inference_pipeline.md`, `docs/checkpoints.md`, and
  `docs/gpt2_crisis_experiment.md` and
  `docs/crisis_irm_target_count_ablation.md`.
- Use the seven selected reduced-target checkpoints and the compatible
  12-target baseline. Keep the checked-in `multi_signal_edge_input.csv` panel,
  its manifest, signal order, greedy decoding, and 32-new-token limit unchanged.
- Do not use a checkpoint from another target map. Do not analyze outcomes yet.

## Detailed Implementation Description

For each variant on the Windows execution machine, make a run-specific
evaluation copy of its training configuration. Add the exact selected
`irm.checkpoint_path`, set `inference.dataset_path` to
`datasets/crisis/multi_signal_edge_input.csv`, and set `output.file` to a
distinct panel CSV within that variant's run directory. Preserve all other
settings. Load-test it and run, for example:

```powershell
python src/injected_inference.py path/to/6-spaced-panel-config.yaml --variant compare
```

Repeat with each variant's config and selected checkpoint. Generate a baseline
panel with the compatible 12-target checkpoint unless an existing 3,200-row
artifact has matching code, checkpoint, input, and generation provenance.
Record exact config and checkpoint paths, checksums, commit, device, command,
and completion. Preserve the original one-hot comparison output paths.

Validate every 3,200-row CSV against the panel input: exact row count and order, question
text, five signal columns and values, required header, and non-empty base and
IRM response fields. Because base inference is deterministic and shared, base
responses should match across all variants for each input row. Treat a mismatch
as an integrity failure.

```text
for each variant and the compatible baseline:
    load selected checkpoint with matching configuration
    run paired comparison on the fixed 3,200-row panel
    validate schema, row order, signals, and complete responses
assert base responses agree row-by-row across variants
record artifact provenance
```

## Expected Error Behavior

- Missing or incompatible checkpoints stop that comparison before acceptance.
- Interrupted or partial output is incomplete and must not be merged with
  manually generated rows.
- Schema, row-order, signal, missing-response, or deterministic-base mismatch
  rejects the artifact without editing generated text.

## Validation Steps and Acceptance Criteria

1. Confirm selected checkpoints and unique output paths.
2. Run all seven reduced-target comparisons and the matching baseline on the
   same 100 questions and 32 signal conditions.
3. Validate each complete CSV against the panel input and manifest, including
   500 one-signal and 1,000 two-signal rows per variant.
4. Confirm row-by-row base-response equality across outputs.
5. Record actual paths, checksums, durable artifact location and retrieval
   method, and validation results in `docs/crisis_irm_target_count_ablation.md`.
6. Inspect the diff and leave changes unstaged.

Accept only with complete, provenance-backed, validated outputs for every
variant and baseline. Update `status.md` as required by `AGENTS.md`.
