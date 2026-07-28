# Task 3: Make Checkpoint Validation Provider-Neutral

## Context

Checkpoint validation currently assumes the Llama canonical IRM prefix
`model.irm.`. GPT-2 correctly registers the same model-independent injection
module beneath `transformer.irm`, so validation must identify the attached
module's actual registration path without teaching generic code about provider
layer layouts.

## Prerequisites

- Tasks 0-2 are complete and approved.
- Read `docs/checkpoints.md`.
- Preserve existing full-state checkpoint files and legacy Llama aliases.

## Scope Boundaries

- Generalize validation for registered IRM state only.
- Do not introduce IRM-only checkpoints, format versioning, conversion, or
  optimizer-state changes.
- Do not change the canonical Llama or GPT-2 registration locations.

## Detailed Description

Add a focused checkpoint utility that resolves the attached injection module's
state prefix by identity:

```python
def find_injection_state_key_prefix(model_bundle):
    if model_bundle.injection is None:
        return None

    injection_module = model_bundle.injection.module
    for module_name, module in (
        model_bundle.model.named_modules()
    ):
        if module is injection_module:
            if not module_name:
                raise ValueError(...)
            return f"{module_name}."

    raise ValueError(
        "Injection module must be registered beneath the model"
    )
```

`CheckpointIO.load()` resolves this prefix and passes it to both validation
stages.

Pre-load validation follows:

```text
IRM bundle:
  require at least one key under the resolved prefix
  unless base-to-IRM initialization is explicitly allowed

Base bundle:
  reject state keys containing an exact "irm" path segment
```

Post-load validation follows:

```text
base-to-IRM initialization:
  allow missing keys only beneath the resolved injection prefix

normal loading:
  reject all missing canonical keys

IRM loading:
  continue allowing legacy Llama aliases under
  model.layers.<layer>.irm.*
```

Prefix-based pre-validation must still accept legacy `basic_forward` keys beneath
the canonical registered module so `FeedForwardIRM._load_from_state_dict()` can
translate them during loading.

Keep reusable state-key messages and path fragments in checkpoint constants.

## Expected Error Behavior

- Fail if an IRM bundle has no injection handle or its module is not registered
  beneath the language model.
- Reject an IRM checkpoint with no state under the attached module's canonical
  prefix.
- Reject any base checkpoint containing an exact `irm` state path segment.
- During base initialization, report every missing non-IRM or unexpected
  non-legacy key.
- Error messages must report the resolved prefix and mismatching keys where
  applicable.

## Validation

- Test prefix discovery for Llama `model.irm.` and GPT-2 `transformer.irm.`.
- Test GPT-2 initialization from a base checkpoint where only
  `transformer.irm.*` keys are missing.
- Test full GPT-2 IRM save/load round trip.
- Test rejection of base/IRM variant mismatches and malformed state.
- Retain tests for canonical and legacy Llama checkpoints, including
  `basic_forward` translation.
- Run:

```bash
PYTHONPATH=src python -m unittest tests.test_checkpoint_io
PYTHONPATH=src python -m unittest discover -s tests
```

- Update checkpoint and architecture documentation.
- Inspect the unstaged diff and confirm it contains only this task.

## Acceptance Criteria

- Checkpoint loading contains no assumption that canonical IRM state begins with
  `model.irm.`.
- GPT-2 and Llama base-to-IRM initialization allow only their registered IRM
  state to be absent.
- Full GPT-2 IRM checkpoints validate and load.
- Existing Llama full-state and legacy compatibility remains intact.
- Checkpoint file shape remains `{"state_dict": full_model_state}`.
- Required documentation and the complete test suite are current and passing.
