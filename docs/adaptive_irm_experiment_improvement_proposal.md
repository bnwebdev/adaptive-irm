# Adaptive IRM Experiment Improvement Proposal

## Original Observed Issue

Comparison inference was run after training the five-signal adaptive IRM:

```bash
python src/injected_inference.py \
  configs/gpt2_crisis_5_signals_all_layers.yaml \
  --variant compare
```

Prompt shown in the captured output:

```text
Describe what is happening around?
```

The frozen base GPT-2 produced a fluent but generic continuation:

```text
The first thing that comes to mind is that the world is changing. The world is
changing because of the global warming. The world is changing because of ...
```

Adaptive IRM responses changed with the supplied one-hot signals but were mostly
fragmented. Representative captured excerpts include:

```text
RTThe::fire:fire evacuation around,,,,,,,,,,,,,,,,
#Cloneai: are people to to to to to to the?
RTj________________________________________
RTj_____: is the around? is? is? is? is? is?
RTSL____________________________
```

Observed behavior contains two separate results:

1. **Signal conditioning works.** Wildfire signal produced `fire` and
   `evacuation`, despite wildfire examples forming only 5.4% of the dataset.
2. **Fluency preservation fails.** IRM responses contain repeated punctuation,
   underscores, malformed tokens, repeated words, and broken syntax while base
   output remains fluent under the same prompt and decoding settings.

This proposal targets the second result without discarding the successful
dataset-to-signal mapping demonstrated by the first.

## Goal

Preserve successful crisis-signal conditioning while restoring GPT-2 fluency.
Current wildfire inference produces relevant concepts such as `fire` and
`evacuation`, even though wildfire rows form only 5.4% of the dataset. This is
evidence that one-hot signal alignment and adaptive IRM conditioning work.

Primary failure is language quality: IRM output becomes punctuation-heavy,
fragmented, and repetitive while the frozen base model remains fluent.

## Findings

### 1. Double-Shifted Causal-LM Labels

**Impact: 5/5 — confirmed bug**

`DataSet` currently shifts token IDs when creating labels. Hugging Face GPT-2
performs another causal shift internally.

```text
Expected target: How -> can
Current target:  How -> Air
```

The IRM therefore learns two-token-ahead prediction. Expected effects include
skipped words, misplaced punctuation, broken local syntax, and unstable
continuations.

**Proposed change:** provide unshifted token sequences as labels and let GPT-2
perform the only causal shift.

### 2. Padding and EOS Tokens Contribute to Loss

**Impact: 5/5 — confirmed bug**

Every batch is padded to 128 tokens. GPT-2 uses EOS as its padding token, and
padded label positions currently retain that token ID instead of the ignored
label value `-100`.

Measured crisis-dataset token lengths:

- median: 38 tokens;
- mean: 39.5 tokens;
- configured sequence length: 128 tokens;
- mean padding fraction: approximately 69%;
- rows longer than 128 tokens: 23 of 41,152.

Most supervised positions therefore reward EOS prediction. Training loss,
validation loss, early stopping, and checkpoint selection are dominated by
padding rather than useful language modeling.

**Proposed change:** pad labels with `-100`. Keep padding IDs in `input_ids` and
retain the attention mask. Consider dynamic batch padding to reduce unnecessary
compute, but label masking is the required correctness fix.

### 3. Unbounded IRM Deltas Affect All GPT-2 Layers

**Impact: 5/5 — confirmed architecture risk**

Current configuration injects directly into GPT-2 layers 0 through 11. The IRM
contains 38,958,336 trainable parameters. Each learned delta is added without a
gate, scale, norm constraint, or base-model preservation loss.

This gives the IRM enough capacity to overwrite pretrained syntax throughout the
model. Successful crisis concepts can coexist with destroyed fluency because
semantic steering and delta magnitude are not controlled separately.

**Proposed changes:**

- apply `hidden_states + alpha * delta` with `alpha` initialized to zero or a
  small value;
- start with upper-layer targets, such as layers 8 through 11;
- log `delta_norm / hidden_state_norm` for every target layer;
- add delta-norm regularization;
- add KL divergence against frozen base-model logits where base behavior should
  remain stable.

The existing `regularize_loss` configuration field does not currently apply a
training penalty and must not be treated as active protection.

### 4. Checkpoint Selection Uses a Corrupt Objective

**Impact: 4/5 — confirmed consequence**

Early stopping and `save_top_k` use validation loss produced by the double-shifted
and unmasked labels. A selected low-loss checkpoint may be best at predicting
two-token-ahead targets and EOS padding, not fluent text.

**Proposed change:** discard earlier checkpoint rankings after label fixes.
Retrain from the clean GPT-2 base checkpoint. Select checkpoints using corrected
non-padding validation loss plus fixed per-signal generation samples.

### 5. Training and Inference Formats Differ

**Impact: 2/5 — secondary quality issue**

Training rows contain a generated extractive question followed by a raw tweet.
Inference requests a general crisis description. This mismatch can reduce answer
quality, but it does not explain successful wildfire-specific activation or the
global punctuation collapse.

**Proposed change:** after core correctness fixes, add prompt/response examples
matching intended inference requests. Mask prompt tokens with `-100` when only
response generation should contribute to loss.

### 6. Crisis Classes Are Imbalanced

**Impact: 2/5 — secondary robustness issue**

```text
hurricanes   27,443  66.7%
earthquakes   6,974  16.9%
cyclones      3,933   9.6%
wildfires     2,242   5.4%
floods          560   1.4%
```

Signal-aware splitting preserves these ratios; it does not balance training.
Imbalance may reduce minority-signal coverage, especially floods. It is not the
primary cause of punctuation failure: wildfire inference already demonstrates
correct minority-signal association.

**Proposed change:** evaluate corrected training first. Add class-balanced
batches, weighted sampling, or more minority data only if per-signal metrics show
a remaining gap.

## Proposed Experiment Sequence

### Experiment 1: Correct Training Objective

Change only label construction and padding masking:

1. use unshifted labels;
2. mask padded labels with `-100`;
3. regenerate prepared data if representation changes;
4. retrain with current signals and dataset;
5. compare corrected validation loss and five fixed inference requests.

This experiment isolates confirmed loss bugs while preserving dataset, signal
order, IRM architecture, and class distribution.

### Experiment 2: Control Injection Magnitude

If Experiment 1 restores some fluency but IRM output remains unstable:

1. add per-layer delta diagnostics;
2. introduce zero-initialized or small learned gates;
3. target upper layers first;
4. compare semantic relevance, fluency, and delta-to-hidden norm ratios.

### Experiment 3: Preserve Base Behavior

Add neutral examples and a KL preservation objective. Measure whether signal
changes remain crisis-specific without degrading ordinary token distributions.

### Experiment 4: Improve Task Fit and Balance

Only after objective and injection fixes:

1. add description-and-response training examples matching inference;
2. inspect per-signal results;
3. balance classes only where measured performance requires it.

## Evaluation Requirements

Every experiment should report:

- non-padding validation loss and perplexity;
- generated token IDs and decoded text for fixed prompts;
- results for all five one-hot signals;
- base and IRM output pairs under identical decoding settings;
- repetition rate and premature-EOS rate;
- per-layer `delta_norm / hidden_state_norm`;
- per-signal semantic relevance and fluency observations.

Useful signal control requires both conditions:

1. requested crisis concepts change with the one-hot signal;
2. grammar and continuation quality remain close to the frozen base model.

## Acceptance Criteria

Improved experiment is accepted when:

- labels receive exactly one causal shift;
- padded labels use `-100` and do not affect loss;
- selected checkpoint uses corrected validation metrics;
- every one-hot signal produces distinguishable, relevant crisis content;
- wildfire retains fire or evacuation relevance;
- output avoids punctuation collapse, repeated fragments, and premature EOS;
- injection magnitude remains measured and bounded;
- base-model fluency is substantially preserved.

## Recommendation

Do not change crisis labels or replace the dataset before Experiment 1. Existing
wildfire result shows dataset-to-signal mapping works. First retraining priority:
fix double label shift and padding loss. Second priority: bound all-layer IRM
deltas.
