# Task 0: Define Adaptive Signal Configuration

## Context

Adaptive IRM needs one stable, model-independent description of how many signal
neurons an experiment uses, which raw dataset columns provide those values, and
which values accompany inference prompts. Establishing these typed contracts
first lets later model, data, training, and inference tasks share the same
validation rules. The default must describe the existing ordinary IRM exactly.

## Prerequisites

- The Adaptive IRM Context Signals plan is approved.
- Read `docs/configuration.md`, `docs/data_pipeline.md`, and
  `docs/inference_pipeline.md`.
- Preserve all existing configuration fields and defaults.

## Scope Boundaries

- Add configuration types, constants, parsing, and cross-section validation.
- Add a small reusable signal-vector validation utility in its own file.
- Add the typed generation-request value object used by later inference work.
- Do not change `FeedForwardIRM`, dataset preparation, batching, training, or
  actual model generation in this task.
- Do not add crisis-specific field names or assume a fixed number of signals.

## Detailed Implementation Description

Add `signal_dimension: int = 0` to `IRMSpec` and parse
`irm.signal_dimension` as a non-negative, non-boolean integer. Add
`signal_columns: tuple[str, ...] = ()` to `DataSpec`; parse
`data.signal_columns` as a list of non-empty, unique strings while preserving
order.

Add an immutable `SignalStratificationSpec` with one user-facing field:

```python
@dataclass(frozen=True)
class SignalStratificationSpec:
    enabled: bool = False
```

Parse it from:

```yaml
data:
  signal_stratification:
    enabled: true
```

Omission must preserve the current random splitting behavior. Do not expose
severity boundaries, bin counts, active-count rules, or algorithm-specific
options in experiment YAML.

Introduce one focused utility that normalizes and validates a sequence of signal
values:

```python
def validate_context_signals(
    values: Sequence[object],
    expected_dimension: int,
    location: str,
) -> tuple[float, ...]:
    if len(values) != expected_dimension:
        raise ConfigurationError(...)
    normalized = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in normalized):
        raise ConfigurationError(...)
    if any(value < 0.0 or value > 1.0 for value in normalized):
        raise ConfigurationError(...)
    return normalized
```

The production implementation must reject booleans and provide errors that name
the exact configuration or data location. It must not accept arbitrary objects
merely because `float(object)` happens to succeed.

Add a `GenerationRequest` dataclass containing a non-empty prompt and an ordered
signal tuple. Extend `InferenceSpec` with typed requests while retaining the
existing `prompts` tuple as the zero-signal compatibility surface. The YAML
contract may represent adaptive inputs as:

```yaml
inference:
  requests:
    - prompt: "Assess the current conditions."
      signals: [0.8, 0.0, 0.3]
```

Keep `inference.prompts` valid for `signal_dimension == 0`. Reject mixing
`prompts` and `requests` in one configuration so ordering and overrides are
unambiguous.

After individual sections are parsed, validate relationships in one focused
experiment-configuration validator:

```text
if irm is absent:
    adaptive data columns and adaptive inference requests are invalid
if irm.signal_dimension == 0:
    data.signal_columns must be empty
    signal stratification must be disabled
    every request signal tuple must be empty
if irm.signal_dimension > 0:
    when data is present, len(data.signal_columns) must equal the dimension
    every configured adaptive request must have exactly the dimension
```

Configuration files used only for setup/base inference may omit `irm` and keep
the existing prompt-only behavior.

## Expected Error Behavior

- Reject negative, boolean, string, and fractional signal dimensions.
- Reject non-list signal-column declarations, empty column names, duplicates,
  and a count different from the adaptive dimension.
- Reject a non-mapping signal-stratification section, a non-boolean `enabled`,
  or enabling signal stratification without positive signal dimension and
  configured signal columns.
- Reject mixed `inference.prompts` and `inference.requests`.
- Reject empty/non-string request prompts and signal values that are missing,
  extra, boolean, non-numeric, non-finite, or outside `[0, 1]`.
- Error messages identify the full field or request index and expected dimension.
- Do not silently infer dimensions, clamp values, or fill missing positions.

## Validation

- Extend experiment-configuration tests for defaults and every invalid case.
- Verify all checked-in existing YAML files still load and resolve
  `signal_dimension == 0`, empty signal columns, and prompt-only inference.
- Add unit tests for the reusable signal validator and immutable generation
  request.
- Run:

```bash
PYTHONPATH=src python -m unittest tests.test_experiment_configuration
PYTHONPATH=src python -m unittest discover -s tests
```

- Update `docs/configuration.md` with the implemented fields and relationships.
- Inspect the unstaged diff and confirm it contains only Task 0 scope.

## Acceptance Criteria

- Ordinary configurations are unchanged and receive explicit zero-signal typed
  defaults.
- Adaptive configurations express arbitrary signal dimensions, ordered dataset
  columns, optional signal-aware splitting, and per-prompt inference vectors
  without domain-specific code.
- All malformed and inconsistent signal contracts fail during configuration
  loading with actionable messages.
- No model, prepared-data, training, or runtime behavior changes yet.
