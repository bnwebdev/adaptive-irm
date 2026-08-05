# Task 0: Correct Causal Language-Model Label Alignment

## Context

`DataSet` currently creates labels shifted one token ahead. Hugging Face causal
language models shift supplied labels internally, producing an unintended
two-token prediction target. This task restores one causal shift without changing
padding policy, dataset contents, signal vectors, or IRM behavior.

## Prerequisites and Scope Boundaries

- This task requires explicit approval.
- Read `docs/data_pipeline.md`, `docs/training_pipeline.md`, and
  `docs/adaptive_irm_experiment_improvement_proposal.md`.
- Change only sequence and label alignment plus focused tests and affected docs.
- Do not change padding labels to `-100`; Task 1 owns padding masking.
- Do not change tokenization, signals, model architecture, configs, or checkpoints.

## Detailed Implementation Description

Build one model sequence containing source tokens and the intended terminal EOS
within the configured maximum length. Return identical token IDs for `input_ids`
and unpadded labels. Hugging Face then compares each logit to the following label
through its internal causal shift.

Handle short and maximum-length examples explicitly. Do not create a sequence
longer than `maximum_sequence_length`. Preserve current truncation semantics as
closely as possible while ensuring label and input lengths match.

```python
token_ids = prepared_token_ids
if len(token_ids) < maximum_sequence_length:
    model_token_ids = token_ids + [end_of_sequence_token_id]
else:
    model_token_ids = token_ids[:maximum_sequence_length]

input_ids = model_token_ids
labels = model_token_ids.copy()
return input_ids, labels, optional_context_signals
```

## Expected Error Behavior

- Existing malformed prepared-token and context-signal errors remain unchanged.
- Empty or boundary-length sequences must not produce mismatched input and label
  lengths.
- No hidden fallback may reintroduce manual label shifting.

## Validation Steps and Acceptance Criteria

1. Add tests proving `input_ids == labels` before padding.
2. Add a token-level regression test proving GPT-2 performs `token[t] ->
   token[t+1]`, not `token[t] -> token[t+2]`.
3. Cover short, exact-boundary, truncated, zero-signal, and adaptive examples.
4. Run focused dataset and training tests.
5. Update `docs/data_pipeline.md` and `docs/training_pipeline.md`.
6. Inspect diff; confirm no padding-mask or IRM changes.

Accepted only when one causal shift is proven and all new changes remain
unstaged.
