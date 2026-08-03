# Task 3: Train with Adaptive Signal Batches

## Context

Prepared adaptive datasets now contain row-level signal vectors, but the current
Lightning dataset emits only token IDs and labels, and the training task sends
only language-model inputs. This task carries the vectors through collation and
supplies each batch's values as a scoped input to its model forward.

## Prerequisites

- Tasks 0 through 2 are complete and approved.
- Read `docs/data_pipeline.md` and `docs/training_pipeline.md`.
- Preserve the existing ordinary three-tensor batch contract.

## Scope Boundaries

- Extend `DataModule`/`DataSet` and the training/validation steps.
- Pass the expected signal dimension explicitly from the validated experiment
  through training orchestration.
- Do not alter optimizer selection, model freezing, label semantics, checkpoint
  selection, callbacks, or trainer construction.
- Do not implement inference wiring in this task.

## Detailed Implementation Description

Give `DataModule` and `DataSet` an explicit `signal_dimension`. For zero signals,
read the current `Tokenized_Data` field and return the current item/batch forms:

```text
item:  (input_ids, labels)
batch: (input_ids, attention_mask, labels)
```

For a positive dimension, require `Context_Signals` in the prepared frame,
validate every item vector defensively, and return:

```text
item:  (input_ids, labels, context_signals)
batch: (input_ids, attention_mask, labels, context_signals_tensor)
```

The collated signal tensor must have shape `[batch_size, signal_dimension]` and a
floating dtype. Refactor dataset column access to use shared named constants so
the optional third column cannot change how token IDs are selected.

Training orchestration passes `configuration.irm.signal_dimension` into the data
module. `CausalLMTrainingTask` handles both explicit batch forms:

```python
if len(batch) == 3:
    input_ids, attention_mask, labels = batch
    context_signals = None
else:
    input_ids, attention_mask, labels, context_signals = batch

with self.injection.use_context_signals(context_signals):
    output = self.language_model(...)
```

One scope receives the complete `[batch_size, signal_dimension]` matrix. It is
valid and expected for different batch rows to have different signal vectors.
The IRM expands each row across only that row's sequence positions before
concatenation with the attention-derived hidden states.

Use one focused batch-unpacking utility if necessary to avoid duplicating
non-obvious validation between training and validation. The signal scope must end
after each forward even if that forward raises. Ordinary batches open a
zero-signal scope, so stale adaptive state cannot survive a previous call.
Lightning device transfer should move the signal tensor with the rest of the
batch before it is supplied to the scope.

## Expected Error Behavior

- Positive-dimension training fails if `Context_Signals` is absent, malformed,
  or has the wrong dimension.
- Zero-dimension training fails if a non-empty signal column/batch is supplied.
- Reject unexpected batch arity with an error describing the accepted forms.
- Never reuse a prior batch's signals when a current batch is invalid, absent,
  or raises during its forward.
- Existing missing-prepared-file errors remain unchanged.

## Validation

- Extend dataset/data-module tests for zero-signal three-tensor batches and
  adaptive four-tensor batches, including shape, dtype, ordering, and invalid
  prepared artifacts.
- Extend training-task tests to assert the handle scopes `None` for ordinary
  batches and the exact tensor for adaptive training and validation batches,
  then exits the scope after each forward.
- Add an adaptive one-step optimization regression that inspects the first
  linear layer directly and proves:
  - its signal-connected columns receive nonzero gradients for a deterministic,
    non-degenerate batch;
  - an optimizer step changes at least one signal-connected weight;
  - frozen base-model parameters remain bitwise unchanged.
- Add a counterfactual training-path regression using identical token inputs and
  different signal vectors, proving each row reaches the IRM with its own vector
  and can produce different deltas.
- Extend training orchestration tests to assert signal dimension propagation.
- Run:

```bash
PYTHONPATH=src python -m unittest \
  tests.test_data_preparation \
  tests.test_causal_lm_training_task \
  tests.test_training_migration

PYTHONPATH=src python -m unittest discover -s tests
```

- Update `docs/data_pipeline.md` and `docs/training_pipeline.md`.
- Inspect the unstaged diff and confirm it contains only Task 3 scope.

## Acceptance Criteria

- Every adaptive batch supplies its own ordered signal matrix to the IRM before
  training and validation forwards.
- The normal language-model loss trains the first-layer weights connected to
  signal inputs without requiring gradients on the signal values themselves.
- Signals follow normal Lightning device movement and match model computation
  dtype/device when consumed.
- Ordinary datasets and training retain their current item and batch structures.
- Freeze policy, optimizer membership, losses, metrics, and checkpoint behavior
  remain unchanged apart from adaptive conditioning.
