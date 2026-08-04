# Task 2: Compare GPT-2 Base and Crisis-Signal IRM Inference

## Context

Paired deterministic inference checks whether the trained IRM changes output in
response to each crisis signal while the frozen GPT-2 base, prompt, and generation
settings remain constant.

## Prerequisites and Scope Boundaries

- Task 1 must be done and this task explicitly approved.
- Read `docs/inference_pipeline.md`, `docs/checkpoints.md`, and
  `docs/gpt2_crisis_experiment.md`.
- The exact selected checkpoint must load into the matching five-signal bundle.
- Add only that checkpoint to `irm.checkpoint_path`.
- Use the five configured one-hot requests and existing greedy 32-token settings;
  do not tune prompts, sample alternatives, or change signals.

## Detailed Implementation Description

Add the repository-relative selected checkpoint path, then load both the base and
IRM variants and confirm matching `gpt2_base` profiles. Run:

```bash
python src/injected_inference.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  --variant compare
```

Require exactly five labeled base/IRM pairs. Record generated text verbatim and
compare crisis specificity, response focus, fluency, repetition, and whether
outputs differ across signal vectors without claiming statistical effectiveness.

```python
configuration.irm.checkpoint_path = selected_checkpoint
base_bundle = load_base_bundle(configuration)
irm_bundle = load_irm_bundle(configuration)
assert_matching_profiles_and_five_signal_dimension(base_bundle, irm_bundle)
comparisons = compare(configuration.inference.requests)
assert len(comparisons) == 5
record_exact_outputs_and_limited_observations(comparisons)
```

## Expected Error Behavior

- Missing/incompatible checkpoints, profile or signal-dimension mismatches, and
  request/vector validation failures stop comparison before acceptance.
- Partial output or fewer than five pairs remains incomplete.
- Generated text is not manually cleaned or selectively omitted.

## Validation Steps and Acceptance Criteria

1. Add and configuration-load the selected checkpoint path.
2. Load both variants and verify profile compatibility and dimension five.
3. Run compare mode for all five one-hot requests.
4. Verify five complete labeled pairs and no sequence-limit errors.
5. Record exact outputs and restrained observations in the experiment document.
6. Re-read config/docs for signal-order and checkpoint consistency.
7. Inspect the diff and leave changes unstaged.

The task is accepted only when all five comparisons and documentation are
complete; only then may the crisis experiment plan be marked done.
