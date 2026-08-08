# Inference Pipeline

## Entrypoint and Modes

Inference is started from the repository root with an explicit mode:

```bash
python3 src/injected_inference.py \
  configs/<configuration>.yaml \
  --variant base

python3 src/injected_inference.py \
  configs/<configuration>.yaml \
  --variant irm

python3 src/injected_inference.py \
  configs/<configuration>.yaml \
  --variant compare
```

`--prompt` may be repeated to override zero-signal `inference.prompts`:

```bash
python3 src/injected_inference.py \
  configs/<configuration>.yaml \
  --variant compare \
  --prompt "First prompt" \
  --prompt "Second prompt"
```

At least one configured request, configured dataset row, or command-line prompt
is required. All modes load the validated `ExperimentConfig` and construct models
and tokenizers only through the shared `ModelFactory`. The script contains
orchestration and labeled printing; it does not import a concrete Llama or GPT-2
model or tokenizer. The same commands support `llama2_7b_chat`,
`llama2_13b_chat`, and `gpt2_base`.

Base mode creates a `ModelVariant.BASE` bundle and loads `model.weights_path` when
that optional path is configured. IRM mode creates a `ModelVariant.IRM` bundle from
the required `irm` section and loads the required `irm.checkpoint_path`. Compare
mode creates both bundles, loads each configured checkpoint, and rejects bundles
whose resolved profile names differ.

CUDA is selected when `torch.cuda.is_available()` is true; otherwise inference uses
CPU.

## Dataset-Driven Comparison

Large comparisons can use `inference.dataset_path` instead of listing prompts or
requests in YAML. The CSV header must be exactly `question`, followed by the
configured `data.signal_columns` in their existing order for a positive signal
dimension. A zero-signal input contains only `question`.

```csv
question,wildfires,cyclones,earthquakes,hurricanes,floods
How can emergency responders help?,1,0,0,0,0
```

The reader preserves row order, requires at least one row, rejects missing,
extra, reordered, or duplicate columns, and reports invalid questions or signals
with their file and CSV row number. Signal values use the same finite `[0, 1]`
validation as configured requests. Dataset input, configured prompts, and
configured requests are mutually exclusive. Repeated command-line `--prompt`
options still override the configured dataset for one run.

Output destinations are independent:

```yaml
output:
  root_directory: runs/crisis
  experiment_name: crisis
  console: false
  file: runs/crisis/comparison.csv
```

`console` defaults to `true`, while `file` defaults to absent. This switch controls
generated response bodies; concise operational status and progress messages remain
visible for long runs. Disabling console without configuring a file is invalid.
File output currently requires
`--variant compare` and writes `question`, `base_response`, `irm_response`, then
the configured signal columns. Standard CSV quoting preserves commas and quotes.
Line breaks generated inside response text are replaced with spaces so every
comparison record occupies one physical line and remains usable in GitHub's CSV
preview and line-oriented tools. The writer uses LF record endings to avoid Git
whitespace warnings. Parent directories are created when needed.

Every inference run prints its variant, request count, and selected device before
model generation. Each model branch reports progress after every 200 completed
requests and again on its final request. Compare mode therefore reports the base
and IRM branches independently. When file output succeeds, a final message records
the number of comparison rows and destination path. Messages are flushed
immediately so they remain visible in remote and redirected process logs.

Adaptive IRM and compare modes consume `inference.requests`, where every prompt
has an ordered vector matching `irm.signal_dimension`. Command-line adaptive
overrides pair repeated options positionally:

```bash
python3 src/injected_inference.py \
  configs/adaptive_irm.example.yaml \
  --variant irm \
  --prompt "Assess first conditions" \
  --signals 0.8,0.0,0.3 \
  --prompt "Assess second conditions" \
  --signals 0.0,0.6,0.1
```

Adaptive IRM/compare overrides require exactly one `--signals` occurrence per
`--prompt`. Each comma-separated value is validated as finite and within `[0, 1]`,
and errors identify the request index. `--signals` without `--prompt`, malformed
pairs, and signal arguments for a zero-signal experiment are rejected. Base mode
continues to accept prompt-only overrides, including when inspecting an adaptive
experiment, but rejects configured or command-line non-empty signals.

## Shared Generation

`InferenceRunner` operates only on `ModelBundle` and ordered `GenerationRequest`
values. Existing prompt tuples are converted to empty-signal requests by the
entrypoint compatibility adapter. For every request it:

1. moves the model and tokenized prompt to the selected device;
2. validates the signal count against the bundle injection dimension;
3. calls the public tokenizer interface with `return_tensors="pt"`;
4. verifies that prompt tokens plus `max_new_tokens` do not exceed the bundle's
   effective sequence length;
5. creates one floating signal tensor with shape `[1, signal_dimension]`;
6. runs `model.generate()` under `torch.no_grad()` and one injection signal scope;
   and
7. decodes the first generated row with `skip_special_tokens=True`.

The scope encloses the complete Hugging Face generation call, including every
incremental forward made by cached generation. It exits before the next request
and clears context after success or failure. Zero-signal IRM requests bind `None`.
Base requests carry no signals and open no injection scope.

An exact-boundary request is valid. An overflow raises `ValueError` before
generation and reports the prompt count, requested new-token count, total, and
effective maximum. Inference never silently truncates or clamps these values.
GPT-2 uses 1024 when `model.maximum_sequence_length` is omitted; the checked-in
GPT-2 example selects 128, so its prompt and requested generation must fit within
that smaller operational limit.

Generation uses the validated `InferenceSpec` fields:

```python
model.generate(
    **tokenized_prompt,
    max_new_tokens=inference.max_new_tokens,
    do_sample=inference.do_sample,
    temperature=inference.temperature,
    top_p=inference.top_p,
    repetition_penalty=inference.repetition_penalty,
    pad_token_id=bundle.tokenizer.pad_token_id,
)
```

Arguments whose configured value is `None` are omitted. Comparison calls the same
runner for both bundles with identical prompt text and `InferenceSpec`. Its base
branch receives derived empty-signal requests, while its IRM branch receives the
original vectors, so generation settings and token inputs remain comparable without
passing adaptive context into the base model.

Each generation returns an immutable `GenerationResult` containing the variant,
prompt, decoded response text, generated response token IDs, and optional
injection diagnostics. The response tokens are the newly generated suffix; the
input prompt tokens are excluded so paired response comparisons are not biased by
their shared prompt.
Base diagnostics are `None`; IRM diagnostics come through the bundle's public
`InjectionHandle` after its request scope has exited, so they never retain the
transient signal tensor. Compare mode pairs these values in immutable
`ComparisonResult` objects. Printed results start with `[base]` or `[irm]`.

When `output.enable_irm_logging: true`, IRM and comparison modes print one additional
`[irm-diagnostics]` line after each IRM result. Every configured target layer reports
its latest aggregate delta norm, pre-addition hidden-state norm, and
delta-to-hidden ratio; a target not applied in the final model forward is printed as
`not applied`. With cached generation, these values describe the final incremental
forward for that request. Each result owns a defensive scalar snapshot, and the next
request cannot overwrite it. Base mode never prints an IRM diagnostic line.

```text
[irm-diagnostics] layer 8: delta_norm=12.4, hidden_state_norm=98.1, ratio=0.126402
```

The legacy hardcoded prompt list, named `hf_load`/`static_load`/`irm_load` branches,
SentencePiece-specific inference branch, private tokenizer `_decode()` call, and
direct `model.log_irm()` call are no longer part of production inference.
