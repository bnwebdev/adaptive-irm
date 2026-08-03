# Task 4: Run Adaptive Inference End to End

## Context

The adaptive model and training pipeline require an inference path that supplies
each prompt together with its exact context vector for one generation operation.
The vector must remain available across the multiple forwards performed by
cached Hugging Face generation, then leave scope before the next prompt. This
final task completes the user-facing workflow and integration documentation.

## Prerequisites

- Tasks 0 through 3 are complete and approved.
- Read `docs/inference_pipeline.md`, `docs/configuration.md`,
  `docs/model_architecture.md`, and `README.md`.
- Use the `GenerationRequest` and validation contracts introduced in Task 0.

## Scope Boundaries

- Wire adaptive requests through `InferenceRunner` and the inference entrypoint.
- Add an unambiguous command-line override for prompt/signal pairs.
- Preserve current prompt-only commands for zero-signal IRM and base inference.
- Add a generic adaptive example; do not implement a crisis-specific experiment
  or training run.
- Do not alter generation sampling semantics or provider hook positions.

## Detailed Implementation Description

Change the runner's primary boundary from independent prompt strings to ordered
`GenerationRequest` values. A small compatibility adapter may convert existing
prompt sequences into zero-signal requests so current callers remain readable.

For every IRM request:

```text
validate request signal count against bundle IRM signal dimension
convert one vector to tensor shape [1, signal_dimension]
tokenize and validate prompt length
open bundle.injection.use_context_signals(request signals)
call model.generate() under no_grad inside that scope
build the existing GenerationResult
exit the signal scope before processing another request
```

The signal is a per-call input, not lasting IRM setup. Its scope must cover all
internal incremental forwards issued by `generate(..., use_cache=True)` and exit
through a `finally` path after each request so failed generation cannot leak
context into a later call.

No concurrent inference abstraction is required. The entrypoint controls a
sequential request loop and may bind one request's vector immediately before its
single generation operation. Correct prompt/vector pairing and replacement
between sequential requests are required.

Base generation accepts only empty signal vectors. Compare mode uses identical
prompt text and generation arguments for both bundles, invokes the base branch
without signals, and invokes the IRM branch with the request's signals.

Support configured `inference.requests` from Task 0. Extend command-line parsing
with repeatable, positionally paired overrides, for example:

```bash
python3 src/injected_inference.py config.yaml \
  --variant irm \
  --prompt "Assess conditions" \
  --signals 0.8,0.0,0.3
```

Require the number of `--signals` occurrences to match `--prompt` occurrences
for adaptive overrides. For zero-signal use, existing repeated `--prompt` calls
need no `--signals`. Parsing and validation errors must name the failing request.

Add one checked-in generic adaptive configuration example showing named dataset
columns and multiple inference requests. Keep existing examples unchanged so
they continue demonstrating ordinary zero-signal IRM.

## Expected Error Behavior

- Reject missing, extra, malformed, non-finite, or out-of-range request signals
  before model generation.
- Reject non-empty signals for base-only generation.
- Reject mismatched CLI prompt/signal counts and `--signals` without `--prompt`.
- Clear active context after generation success or failure.
- Preserve current prompt-length overflow and missing checkpoint errors.
- Never silently use zero vectors for a positive signal dimension.

## Validation

- Extend runner tests for ordinary compatibility, per-request adaptive input
  scopes, cleanup after success/failure, and cached generation.
- Extend comparison tests to prove identical prompt/generation arguments and
  signal delivery only to the IRM branch.
- Extend entrypoint/argument tests for configured requests, CLI pairs, malformed
  pairs, base rejection, and zero-signal prompt-only compatibility.
- Load the new adaptive example through the real configuration loader.
- Run:

```bash
PYTHONPATH=src python -m unittest \
  tests.test_inference_runner \
  tests.test_inference_entrypoint \
  tests.test_experiment_configuration

PYTHONPATH=src python -m unittest discover -s tests
```

- Update `docs/inference_pipeline.md`, `docs/configuration.md`,
  `docs/model_architecture.md`, `docs/project_overview.md`, and `README.md`.
- Reconcile all documentation with the implemented adaptive data/training/
  inference contract.
- Inspect the unstaged diff and confirm it contains only Task 4 scope.

## Acceptance Criteria

- Adaptive inference accepts one validated vector per prompt from configuration
  or CLI and supplies it to every internal forward of that generation.
- Sequential prompts cannot reuse stale signals, including after exceptions.
- Base and compare modes have explicit, predictable signal behavior.
- Existing zero-signal commands and configuration examples remain valid.
- The full test suite passes and all affected documentation reflects the final
  implemented system.
