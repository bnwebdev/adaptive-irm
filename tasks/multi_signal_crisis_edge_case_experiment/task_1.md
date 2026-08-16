# Task 1: Configure and Validate the Edge-Case Inference Run

## Context

The edge-case input must use the trained crisis IRM without overwriting the
one-hot comparison configuration or artifacts. A separate configuration makes
the external run reproducible and prevents path changes from contaminating the
earlier experiment.

## Prerequisites and Scope Boundaries

- Task 0 must be done and this task explicitly approved.
- Read `docs/configuration.md`, `docs/inference_pipeline.md`,
  `docs/checkpoints.md`, and `docs/gpt2_crisis_experiment.md`.
- Reuse the model, IRM architecture, signal order, generation values, runtime
  seed, and trained checkpoint selected for the completed one-hot comparison.
- Add no training workflow and do not alter the checkpoint or existing one-hot
  input/output artifacts.
- Do not execute the full inference run or analyze generated responses in this
  task.

## Detailed Implementation Description

Add `configs/gpt2_crisis_multi_signal_edge_inference.yaml` as an isolated
inference configuration. It must reference
`datasets/crisis/multi_signal_edge_input.csv` and write paired results to
`datasets/crisis/multi_signal_edge_output.csv`. Preserve greedy decoding and the
same maximum new-token count used by the one-hot comparison. Set the actual IRM
checkpoint path only when its compatible artifact is available on the execution
device, following the existing checkpoint handoff workflow.

Validate all 3,200 requests through the production configuration and CSV loader.
Confirm every prompt fits the model's operational sequence boundary after
reserving generation tokens. Add an experiment-specific artifact validator only
if existing focused functions cannot express the input/manifest invariants;
avoid duplicating generic signal validation.

Record the exact command intended for the execution device:

```bash
python src/injected_inference.py \
  configs/gpt2_crisis_multi_signal_edge_inference.yaml \
  --variant compare
```

```python
configuration = load_experiment_config(edge_configuration_path)
requests = resolve_dataset_generation_requests(configuration)
assert len(requests) == 3200
assert_requests_match_manifest(requests, manifest_path)
validate_checkpoint_contract_when_available(configuration)
validate_generation_boundaries(requests, configuration)
```

## Expected Error Behavior

- A changed model profile, IRM shape, signal order, generation setting, or base
  weight path relative to the reference experiment blocks handoff.
- Missing or incompatible checkpoint, input, or manifest is reported explicitly.
- Any invalid request, input/manifest mismatch, or sequence-boundary violation
  stops before model generation.
- Existing comparison paths must never be used as output destinations.

## Validation Steps and Acceptance Criteria

1. Add focused configuration or validation tests required by the new artifact.
2. Load the new configuration and all 3,200 requests through production code.
3. Verify configuration parity with the reference experiment except for
   experiment name, output root, dataset path, output path, and checkpoint path.
4. Validate exact input/manifest correspondence and model token boundaries.
5. On the execution device, validate checkpoint compatibility without beginning
   the full run.
6. Update `docs/gpt2_crisis_experiment.md` with the configuration, paths, parity
   decisions, validation evidence, and exact handoff command.
7. Inspect the diff for Task 1 scope only and leave all changes unstaged.

The task is accepted when the isolated configuration is reproducible, all input
rows pass production validation, and the external run is ready to start.
