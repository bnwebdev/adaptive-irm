# Task 2: Run and Import the Multi-Signal Comparison Artifact

## Context

The trained checkpoint is available on another execution device. The complete
paired output must be returned and validated locally before behavioral analysis
can use it.

## Prerequisites and Scope Boundaries

- Task 1 must be done and this task explicitly approved.
- Read `docs/inference_pipeline.md`, `docs/checkpoints.md`, and
  `docs/gpt2_crisis_experiment.md`.
- Use the approved configuration, checkpoint, input, manifest, and deterministic
  compare command without changing prompts, signals, ordering, or generation.
- The user owns execution on the checkpoint device and publication of the CSV
  through GitHub. Pull or otherwise receive it only with explicit authorization.
- Do not patch, reorder, deduplicate, or partially regenerate model responses.
- Do not perform semantic/compositional scoring in this task.

## Detailed Implementation Description

Run the recorded compare command on the execution device and return
`datasets/crisis/multi_signal_edge_output.csv`. Validate it against the input and
manifest without regenerating responses: exact row count, order, question text,
signal values, schema, and non-empty paired response fields.

Because base inference receives no context signals and decoding is deterministic,
all 32 base responses for a given question must be byte-identical after the
documented CSV newline normalization. Treat a mismatch as an integrity failure,
not as ordinary model variance. Record the checkpoint, command, commit, execution
device, duration, generation settings, and validation results.

```python
input_rows = load_edge_input()
manifest_rows = load_edge_manifest()
output_rows = load_returned_comparison_output()
assert_exact_input_output_correspondence(input_rows, output_rows)
assert_manifest_join_is_one_to_one(manifest_rows, output_rows)
assert_all_paired_responses_are_present(output_rows)
for question_group in group_by_question(output_rows):
    assert len(set(question_group.base_response)) == 1
record_execution_and_validation_evidence()
```

## Expected Error Behavior

- An interrupted run, absent remote artifact, merge conflict, or incomplete file
  leaves the task in progress.
- Schema, count, order, question, signal, manifest, or response-completeness
  mismatches reject the output without modifying it.
- Non-invariant deterministic base responses block acceptance and require the run
  environment or orchestration to be investigated.
- No partial artifact may be described as a completed experiment.

## Validation Steps and Acceptance Criteria

1. Run the exact approved compare command on the checkpoint device.
2. Confirm successful completion and publish the complete output artifact.
3. Receive the artifact with explicit authorization and verify all 3,200 rows
   correspond exactly to the input and manifest.
4. Verify all 6,400 response cells are non-empty and each question has one
   invariant base response across its 32 conditions.
5. Record execution and validation evidence in
   `docs/gpt2_crisis_experiment.md`.
6. Inspect the diff for Task 2 scope only and leave all changes unstaged.

The task is accepted only when the complete returned output is present locally,
passes correspondence and base-invariance validation, and is documented.
