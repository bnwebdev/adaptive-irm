# Task 0: Add Dataset-Driven Inference and CSV Output

## Context

Current inference accepts configured prompts or adaptive requests and prints all
results. The comprehensive crisis comparison needs to load many questions and
ordered context signals from a CSV and persist paired base/IRM results without
requiring thousands of YAML entries or terminal capture.

## Prerequisites and Scope Boundaries

- This task must be explicitly approved before work begins.
- Read `docs/configuration.md`, `docs/inference_pipeline.md`,
  `docs/gpt2_crisis_experiment.md`, and the existing inference/configuration tests.
- Preserve `inference.prompts`, `inference.requests`, and command-line overrides.
- Add one dataset-path input that is mutually exclusive with configured prompts
  and requests. Do not remove or silently reinterpret existing configuration.
- Input CSV schema is `question` plus the exact `data.signal_columns` when
  `irm.signal_dimension > 0`.
- Add output controls for a console boolean and optional CSV path. Do not add JSON,
  database, streaming, semantic scoring, or dataset-preparation behavior.
- Compare-mode CSV schema is exactly `question`, `base_response`, `irm_response`,
  then configured signal columns. Use standard CSV quoting for embedded commas,
  quotes, and newlines.
- Follow repository file-structure rules: shared constants and reusable utilities
  belong in dedicated files, with no unrelated refactoring.

## Detailed Implementation Description

Extend the immutable validated configuration with a dataset path for inference and
explicit inference-result destinations. The intended YAML shape is:

```yaml
inference:
  dataset_path: datasets/crisis/crisis_comparison_input.csv
  max_new_tokens: 32
  do_sample: false

output:
  root_directory: runs/gpt2_crisis_5_signals_all_layers_v2
  experiment_name: gpt2_crisis_5_signals_all_layers_v2
  console: false
  file: runs/gpt2_crisis_5_signals_all_layers_v2/comparison.csv
```

Choose defaults that preserve existing behavior: console output enabled and file
output absent. Validate that `dataset_path`, `prompts`, and `requests` are mutually
exclusive. When dataset input is selected, require `data` for a positive signal
dimension so signal names and order are explicit.

Load CSV requests through a focused reader. Require a non-empty `question` string
and exactly the configured signal columns; normalize and validate each signal with
the existing `[0, 1]`, finite-number, and dimension rules. Preserve row order and
allow duplicate questions because dataset preparation owns deduplication. Extra
columns should be rejected so accidental schema drift is visible.

Route the resulting `GenerationRequest` values through the existing
`InferenceRunner`. For compare mode, construct output rows by zipping each request
with its paired result and copying signal values under their configured names.
Write the CSV to the configured path, creating only its parent directory. Honor
the console flag independently. Reject an output specification with console
disabled and no file path.

```python
inference_spec = parse_inference_spec(raw_inference)
output_spec = parse_output_spec(raw_output)
validate_exactly_one_configured_input(
    prompts=inference_spec.prompts,
    requests=inference_spec.requests,
    dataset_path=inference_spec.dataset_path,
)
requests = load_requests_from_csv(
    inference_spec.dataset_path,
    question_column="question",
    signal_columns=configuration.data.signal_columns,
    signal_dimension=configuration.irm.signal_dimension,
)
comparisons = inference_runner.compare(
    base_bundle,
    irm_bundle,
    requests,
    inference_spec,
    device,
)
if output_spec.console:
    print_comparisons(comparisons)
if output_spec.file is not None:
    write_comparison_csv(comparisons, requests, output_spec.file)
```

## Expected Error Behavior

- Missing/unreadable CSV files, duplicate headers, missing or extra columns,
  empty questions, malformed signals, and row-level dimension/range failures stop
  inference with the file path and row location in the error.
- Configuring more than one of prompts, requests, and dataset path is rejected
  during configuration loading.
- Positive-dimensional dataset inference without resolvable signal-column names
  is rejected before model construction.
- Console disabled with no output file is rejected rather than running silently.
- An unwritable output path fails visibly and does not report experiment success.
- Existing prompt/request behavior and CLI validation must not regress.

## Validation Steps and Acceptance Criteria

1. Add configuration tests for defaults, valid paths/destinations, mutual
   exclusion, and invalid silent output.
2. Add focused reader tests for zero-signal and adaptive CSVs, row ordering,
   exact schema, and detailed malformed-row errors.
3. Add writer tests for exact column order, correct base/IRM pairing, copied
   signal values, and proper CSV escaping.
4. Extend entrypoint tests for dataset compare mode, console on/off, file output,
   and unchanged prompt/request modes.
5. Run the focused inference and configuration test suites plus the repository's
   normal relevant validation.
6. Update `docs/configuration.md`, `docs/inference_pipeline.md`, the example
   configuration, and `docs/gpt2_crisis_experiment.md`.
7. Inspect the diff for Task 0 scope only and leave all changes unstaged.

The task is accepted when CSV-driven compare inference is fully validated,
existing modes remain compatible, documentation matches implementation, and no
crisis evaluation dataset has yet been generated.
