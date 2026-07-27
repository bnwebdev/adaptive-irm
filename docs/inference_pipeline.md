# Inference Pipeline

## Entrypoint

Inference is started from `src/`:

```bash
python3 injected_inference.py ../configs/<configuration>.yaml
```

The module selects a hardcoded model list and generates from seven hardcoded
prompts. The active list remains `["irm_load"]`, so the executed IRM path still
reads the flat YAML into `Struct`. Hugging Face tokenization on that legacy path
uses `model_name`, sets EOS as the pad token, and stores the resulting pad ID in the
shared configuration.

Module import no longer starts inference. Runtime work is called through `main()`,
which keeps base-only imports independent from the copied IRM implementation.

The device is CUDA only when `CUDA_VISIBLE_DEVICES` is present; otherwise it is CPU.

## Model Branches

`generate_from_model` implements four named branches:

- `hf_load` loads a validated experiment configuration and asks the shared
  `ModelFactory` for a `ModelVariant.BASE` bundle.
- `static_load` creates the same base bundle, loads `model.weights_path`, and accepts
  either the retained `{"state_dict": ...}` wrapper or a plain state dictionary.
  Missing or unexpected keys are reported as an error after diagnostic non-strict
  loading.
- `irm_load` creates the injected causal model from the tokenizer and full
  configuration, then strictly loads `checkpoint["state_dict"]`.
- `irm_deactivated` performs the same injected load and then calls
  `model.get_injection_handle().disable()`, causing target layers to ignore IRM
  deltas.

Both base branches use the model and tokenizer from their bundle, including the slow
tokenizer implementation and profile-owned identifiers. They do not call the
IRM-only logging API. The active source still sets
`model_types = ["irm_load"]`; the migrated base branches remain inactive until the
later inference-unification task changes model selection.

## Prompt Processing and Generation

For each prompt, SentencePiece on the legacy IRM path calls
`encode(prompt, bos=True, eos=False)`. Hugging Face, including factory-backed base
inference, calls `tokenizer.encode(prompt)`. Each result is wrapped as a single-row
tensor.

Generation uses:

```python
model.generate(
    prompt_tokens.to(device),
    max_length=100,
    temperature=None,
    top_p=None,
    repetition_penalty=None,
    do_sample=True,
    pad_token_id=pad_token_id,
)
```

`max_length` is a total sequence limit, despite the local variable being named
`max_gen_len`; the configuration's `max_gen_len` is not used in this loop.
SentencePiece decodes the nested generated list, while Hugging Face uses the private
`tokenizer._decode` method on its first row. The script prints token counts and the
decoded output; it does not write generated text to a result file.

After every IRM prompt, the code calls `model.log_irm()`. Base branches skip this
IRM-only method. For the active injected branch, `do_logging: true` makes the
external `LegacyTensorReporter` turn tensor diagnostics into CSV values and
heatmaps; with logging false, the call is a no-op. `FeedForwardIRM` itself performs
no logging or tensor conversion.
