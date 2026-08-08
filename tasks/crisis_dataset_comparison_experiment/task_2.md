# Task 2: Run and Import the Paired Crisis Inference Artifact

## Context

The comprehensive paired inference run will execute on another device with the
trained checkpoint. Its durable output must be returned through GitHub before this
repository can validate the experiment artifact and consider the run complete.

## Prerequisites and Scope Boundaries

- Tasks 0 and 1 must be done and this task explicitly approved.
- Read `docs/inference_pipeline.md`, `docs/checkpoints.md`, and
  `docs/gpt2_crisis_experiment.md`.
- Use the selected trained checkpoint, prepared inference CSV, and checked-in
  deterministic generation settings without prompt or signal changes.
- Run `--variant compare` so each input produces both a frozen-base and
  signal-conditioned IRM response.
- The user owns execution on the other device and publication of the resulting
  CSV through GitHub. Do not mark the task done while only local plans, commands,
  partial logs, or an unreturned remote artifact exist.
- Do not perform semantic-similarity scoring in this task.

## Detailed Implementation Description

Update the experiment configuration with the actual compatible IRM checkpoint,
prepared inference dataset path, disabled or enabled console output as desired,
and the intended comparison CSV path. Validate configuration and artifact inputs
before handing off the run command.

The expected execution command is:

```bash
python src/injected_inference.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  --variant compare
```

After the user runs inference elsewhere and commits/pushes the output, pull or
otherwise receive it only with explicit authorization. Validate the returned CSV
against the prepared input without regenerating model responses: exact row count,
question order, signal column order and values, non-null response cells, no extra
rows, and no missing rows. Record the artifact path, checkpoint, execution device,
command, generation configuration, and validation evidence.

```python
configuration = load_experiment_config(configuration_path)
validate_checkpoint_and_input(configuration)
hand_off_compare_command(configuration)
wait_for_user_to_publish_output()
returned_output = load_comparison_csv(configuration.output.file)
assert_output_matches_input_rows_and_signals(returned_output, input_rows)
assert_all_responses_present(returned_output)
record_execution_and_artifact_evidence()
```

## Expected Error Behavior

- Missing/incompatible checkpoints, missing prepared input, invalid configuration,
  or signal-dimension mismatch blocks the external run handoff.
- Interrupted inference, a missing GitHub artifact, merge conflict, or user report
  without the actual CSV leaves the task in progress.
- Row-count, order, question, signal, schema, or response completeness mismatches
  reject the returned artifact without modifying it.
- The result CSV is never silently regenerated, reordered, or patched to pass
  validation. A documented storage-only normalization may replace response line
  breaks with spaces without changing response wording or record order.

## Validation Steps and Acceptance Criteria

1. Validate the final configuration, checkpoint compatibility, and prepared input.
2. Provide and record the exact external execution command.
3. Wait for the user to confirm the run and make the complete output CSV available
   through GitHub.
4. Validate exact input/output correspondence and non-empty paired responses.
5. Update `docs/gpt2_crisis_experiment.md` with execution and artifact evidence.
6. Inspect the diff for Task 2 scope only and leave changes unstaged.

The task is accepted only after the complete externally generated output CSV is
present locally and passes all structural and correspondence checks.
