# Multi-Signal Crisis Edge-Case Experiment

## Goal

Measure how the trained five-signal GPT-2 IRM behaves outside its one-hot
training distribution when zero, multiple, or all crisis signals are active.
Use the same held-out questions across every condition so response differences
can be attributed to the signal intervention rather than prompt selection.

This experiment evaluates the existing checkpoint. It does not retrain the IRM,
change its architecture, or treat response change by itself as evidence of
better answers.

## Experimental Design

Select a deterministic panel of 100 unique questions from
`datasets/crisis/comparison_input.csv`: 20 questions whose original label is each
of `wildfires`, `cyclones`, `earthquakes`, `hurricanes`, and `floods`. Crossing
the same panel with every condition avoids reproducing the source dataset's
severe class imbalance and enables paired, within-question comparisons.

Use the complete binary factorial in the fixed configured signal order:

| Family | Conditions | Values | Purpose |
| --- | ---: | --- | --- |
| Zero control | 1 | all `0.0` | Observe adaptive IRM behavior with no declared crisis. |
| One-crisis controls | 5 | one `1.0` | Establish the trained-distribution reference for each signal. |
| Two-crisis combinations | 10 | two `1.0` values | Measure pairwise coexistence, dominance, and interference. |
| Three-crisis combinations | 10 | three `1.0` values | Measure higher-order composition and saturation. |
| Four-crisis combinations | 5 | four `1.0` values | Measure near-full activation and the effect of the omitted crisis. |
| Full activation | 1 | all five values are `1.0` | Observe the most extreme supported binary input. |

There are 32 conditions and 100 questions per condition, producing 3,200 input
rows. This is the complete set of binary vectors for five signals, so no binary
combination is sampled or omitted. Signal cardinality and vector magnitude rise
together in this design. The article must present that as a limitation: the
primary experiment characterizes the system's actual binary multi-signal behavior
but cannot independently identify crisis composition and input-vector norm.

For analysis, retain each question's original crisis label and classify every
condition by whether it includes or excludes that source crisis. This separates
compatible combinations from deliberately conflicting signal assignments.

## Fixed Decisions

- Preserve signal order as `[wildfires, cyclones, earthquakes, hurricanes,
  floods]`.
- Use only unique, held-out questions already present in the audited comparison
  input; do not use training or validation questions.
- Select 20 questions per source crisis with a checked-in deterministic method
  and seed 42. Fail instead of silently reducing a category below 20.
- Enumerate all `2^5 = 32` binary vectors and order them deterministically by
  active-signal count and configured signal order. Place all 100 panel questions
  under each condition.
- Keep the inference input schema unchanged: `question` followed by the five
  signal columns. Store question identity, source crisis, condition family,
  active signals, and active count in a separate manifest joined by exact
  question and signal values.
- Use a separate inference configuration and separate input, manifest, and output
  paths so the existing one-hot comparison artifacts are never overwritten.
- Reuse the trained checkpoint, base weights, tokenizer, prompt handling, and
  deterministic generation settings from the one-hot comparison.
- Run paired base/IRM inference. Repeated deterministic base responses must be
  identical for the same question across all 32 conditions; disagreement is an
  experiment-integrity failure.
- Predefine external embedding anchors for all five crisis labels and freeze the
  embedding model/version before inspecting results. Prefer a primary fixed label
  description per crisis and use bare label names only as a sensitivity analysis.
- Analyze results by active count, exact active set, crisis label, whether the
  source crisis is included, and IRM-versus-base paired contrasts.
- Measure steering separately from answer utility. Crisis-label similarity cannot
  establish that a response answers its question, is fluent, or is correct.
- Treat semantic displacement, dominance, and compositionality as behavior
  measurements, not correctness or safety judgments.

## Execution Flow

```text
select balanced 100-question held-out panel
  -> cross it with all 32 binary signal conditions
  -> validate the input and manifest
  -> run deterministic paired inference with the trained checkpoint
  -> import and validate all 3,200 paired responses
  -> embed responses and frozen crisis-label anchors externally
  -> analyze steering, dominance, composition, utility, and degeneration
  -> produce article-ready methods, figures, tables, and limitations
```

## Task Sequence

| Task | Name | Purpose |
| --- | --- | --- |
| 0 | Prepare the crossed multi-signal edge-case dataset | Add a deterministic retained preparation script and generate the 3,200-row input plus analysis manifest. |
| 1 | Configure and validate the edge-case inference run | Add an isolated inference configuration and validate checkpoint-independent inputs and generation constraints. |
| 2 | Run and import the multi-signal comparison artifact | Execute on the checkpoint device, return the complete output, and validate exact correspondence and base invariance. |
| 3 | Analyze crisis-label embedding results | Import auditable external embeddings and compute predefined paired steering, dominance, interaction, utility, and degeneration results. |
| 4 | Prepare the science-article results package | Produce publication-ready methods, statistical results, figures, tables, captions, and limitations without overstating causality or quality. |

## Completion Criteria

- The selected panel contains exactly 20 unique held-out questions per original
  crisis and has no normalized overlap with training questions.
- The input contains exactly all 32 binary signal vectors per question and 100
  rows per condition, for 3,200 rows total.
- All signal values are finite and within `[0, 1]`; condition families and active
  sets match the definitions above.
- The manifest maps every input row to its source crisis and condition metadata
  without ambiguity.
- The returned paired output contains every input row in order, has no empty
  response, and has one invariant base response per question.
- External response embeddings are compared with frozen crisis-label anchors,
  and row-level results retain exact artifact and model provenance.
- Results use question-level pairing, report uncertainty for predefined primary
  contrasts, and distinguish signal steering from response utility.
- An article-ready package contains reproducible methods, primary and secondary
  outcomes, figures, tables, captions, limitations, and representative examples
  selected by declared rules.
- Documentation records paths, commands, checkpoint, execution environment,
  validation evidence, metrics, limitations, and observed failure modes.

## Task Files

- [Task 0](../tasks/multi_signal_crisis_edge_case_experiment/task_0.md)
- [Task 1](../tasks/multi_signal_crisis_edge_case_experiment/task_1.md)
- [Task 2](../tasks/multi_signal_crisis_edge_case_experiment/task_2.md)
- [Task 3](../tasks/multi_signal_crisis_edge_case_experiment/task_3.md)
- [Task 4](../tasks/multi_signal_crisis_edge_case_experiment/task_4.md)
