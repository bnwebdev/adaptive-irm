# Task 2: Compare GPT-2 Base and IRM Inference

## Context

The trained IRM needs a qualitative smoke check against the same frozen GPT-2
host. Deterministic paired inference makes differences attributable to the
loaded IRM rather than sampling noise.

This task connects the selected checkpoint, runs the supported comparison mode,
and records the actual paired responses for review.

## Prerequisites

- Task 1 is complete and Task 2 is explicitly approved.
- Read `docs/inference_pipeline.md`, `docs/checkpoints.md`, and
  `docs/gpt2_anger_experiment.md`.
- The Task 1 checkpoint selection and exact repository-relative path must be
  known.
- Both the base checkpoint and selected IRM checkpoint must load into matching
  `gpt2_base` bundles.

## Scope Boundaries

- Add the selected checkpoint path to the existing `irm` configuration section.
- Use the four prompts already checked into
  `configs/gpt2_anger_60k_all_layers.yaml`.
- Use the existing greedy decoding settings and 32 new-token limit.
- Run the supported `compare` variant so base and IRM branches receive identical
  prompts and generation settings.
- Record outputs as a smoke comparison only.
- Do not tune prompts, sample multiple responses, change checkpoints, or infer
  statistical alignment quality.

## Detailed Implementation Description

Set the selected repository-relative checkpoint:

```yaml
irm:
  checkpoint_path: runs/gpt2_anger_60k_all_layers/checkpoints/<selected>.ckpt
```

Load both bundles before accepting the configuration. Confirm that the base
bundle loads `model.weights_path`, the IRM bundle loads the selected
`irm.checkpoint_path`, and both resolve to `gpt2_base`.

Run:

```bash
python src/injected_inference.py \
  configs/gpt2_anger_60k_all_layers.yaml \
  --variant compare
```

Capture the labeled base and IRM output for each of the four prompts. Confirm
that every prompt yields exactly one base result and one IRM result and that no
sequence-limit or checkpoint-validation error occurred.

Add the exact paired generated text and a brief, clearly labeled qualitative
observation to `docs/gpt2_anger_experiment.md`. Note visible anger-style markers,
factual/topic preservation, repetition, and fluency degradation without
overstating what four examples establish.

Operational control flow:

```python
configuration.irm.checkpoint_path = selected_checkpoint
base_bundle = create_and_load_base_bundle(configuration)
irm_bundle = create_and_load_irm_bundle(configuration)
assert base_bundle.profile.name == irm_bundle.profile.name

comparisons = inference_runner.compare(
    base_bundle,
    irm_bundle,
    configuration.inference.prompts,
    configuration.inference,
    selected_device,
)
assert_exactly_one_pair_per_prompt(comparisons)
record_exact_outputs_and_limited_observations(comparisons)
```

No new production interface is introduced by this task.

## Expected Error Behavior

- A missing or incompatible selected checkpoint stops comparison before
  generation.
- Missing configured prompts or an effective-sequence-length overflow is
  reported by the existing inference validation.
- A profile mismatch between base and IRM bundles stops comparison.
- Partial output, a process failure, or a missing result pair is recorded as an
  incomplete task rather than silently omitted.
- Generated text is recorded verbatim as experiment output, with no manual
  cleanup that could hide repetition or degradation.

## Validation Steps

1. Add and configuration-load the exact selected `irm.checkpoint_path`.
2. Load the base and IRM bundles through `CheckpointIO`.
3. Verify both bundles resolve to `gpt2_base`.
4. Run supported comparison inference for all four configured prompts.
5. Verify four base/IRM result pairs are printed.
6. Record the exact outputs and restrained qualitative observations in
   `docs/gpt2_anger_experiment.md`.
7. Re-read the configuration and experiment document for checkpoint/path
   consistency.
8. Inspect the unstaged diff and confirm it contains only the approved
   checkpoint-reference and documentation/status changes.

## Acceptance Criteria

- The selected IRM checkpoint path is present in the experiment configuration
  and loads successfully.
- All four prompts produce one deterministic base response and one deterministic
  IRM response.
- The experiment document contains the exact paired outputs and clearly labels
  the comparison as a qualitative smoke check.
- Observations mention style, topic preservation, repetition, and fluency where
  applicable without claiming general alignment success.
- The complete plan is marked done only after documentation and validation are
  complete.
- All repository changes remain unstaged.
