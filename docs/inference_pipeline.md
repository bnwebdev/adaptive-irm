# Inference Pipeline

## Entrypoint

Inference is started from `src/`:

```bash
python3 injected_inference.py ../configs/<configuration>.yaml
```

The module performs work at import level: it reads YAML into `Struct`, constructs an
HF or SentencePiece tokenizer, selects a hardcoded model list, and generates from
seven hardcoded prompts. Hugging Face tokenization uses `model_name`, sets EOS as
the pad token, and stores the resulting pad ID in the shared configuration.

The device is CUDA only when `CUDA_VISIBLE_DEVICES` is present; otherwise it is CPU.

## Model Branches

`generate_from_model` implements four named branches:

- `hf_load` calls the copied base
  `llama_models.llama_for_causal.LlamaForCausalLM.from_pretrained` with the hardcoded
  `meta-llama/Llama-2-7b-hf`, ignoring `config.model_name`.
- `static_load` creates the copied base model from `HFConfig(**model_config)`, loads
  `checkpoint_path`, and applies `checkpoint["state_dict"]` with strict loading.
- `irm_load` creates the injected causal model from the tokenizer and full
  configuration, then strictly loads `checkpoint["state_dict"]`.
- `irm_deactivated` performs the same injected load and then calls
  `model.model.irm.deactivate()`, causing target layers to ignore IRM deltas.

The active source sets `model_types = ["irm_load"]`; the other names are present only
in a trailing comment and are not currently executed.

## Prompt Processing and Generation

For each prompt, SentencePiece calls `encode(prompt, bos=True, eos=False)`.
Hugging Face calls `tokenizer.encode(prompt)`. Each result is wrapped as a
single-row tensor.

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

After every prompt, the code unconditionally calls `model.log_irm()`. This method
exists on the injected model, but not on the base `hf_load` or `static_load` models.
Therefore those base branches would reach an attribute error after generation unless
the call path is changed. For the active injected branch, `do_logging: true` makes
the logger turn captured IRM CSV values into heatmaps; with logging false, the call
is a no-op.
