# Task 1: Exclude Padded Targets from Language-Model Loss

## Context

GPT-2 uses EOS as padding in this repository. Current collator copies that token
ID into padded labels, so padding contributes to cross-entropy. Crisis examples
average 39.5 tokens against a fixed 128-token batch width, making padding the
majority of supervised positions.

## Prerequisites and Scope Boundaries

- Task 0 must be done and this task explicitly approved.
- Read `docs/data_pipeline.md`, `docs/training_pipeline.md`, and Hugging Face label
  behavior already summarized in the improvement proposal.
- Change label padding and focused validation only.
- Keep input padding, attention masks, fixed batch width, signals, and model loss
  API unchanged.
- Dynamic padding is out of scope.

## Detailed Implementation Description

Add a reusable training constant for ignored causal-LM labels. Pad `input_ids`
with tokenizer padding ID. Pad labels with `-100`. Keep attention mask zero on
padded positions.

```python
IGNORED_LABEL_ID = -100

padded_input_ids = input_ids + [padding_token_id] * padding_count
padded_labels = labels + [IGNORED_LABEL_ID] * padding_count
attention_mask[sequence_length:] = 0
```

Tests must verify loss invariance when only ignored padded positions change.

## Expected Error Behavior

- Negative padding counts remain impossible through existing length handling.
- Real EOS targets remain normal vocabulary IDs and contribute to loss.
- Only artificial padding positions receive `-100`.
- Signal batching and error messages remain unchanged.

## Validation Steps and Acceptance Criteria

1. Test exact padded input IDs, labels, and attention masks.
2. Test no `-100` appears inside real sequence positions.
3. Test a real terminal EOS remains supervised.
4. Test loss ignores padded positions.
5. Run focused dataset, data-module, and training-task tests.
6. Update affected data and training docs.
7. Inspect diff; confirm no dynamic-padding or architecture changes.

Accepted only when padded labels cannot affect loss and changes remain unstaged.
