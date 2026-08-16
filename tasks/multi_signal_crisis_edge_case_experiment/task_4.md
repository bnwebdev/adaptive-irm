# Task 4: Prepare the Science-Article Results Package

## Context

The experiment should end with a coherent, publication-ready evidence package,
not only CSV files and aggregate numbers. The package must show the complete
experimental design, lead with predefined outcomes, make interaction patterns
visible, and state the limits of an out-of-distribution inference study on one
checkpoint and one generated-question panel.

## Prerequisites and Scope Boundaries

- Task 3 must be done and this task explicitly approved.
- Require validated inference artifacts, row-level embedding results, final
  statistical outputs, and complete method provenance.
- Target a science-journal article section without claiming a particular journal
  format until the user selects one.
- Report all predefined primary results, including null or unfavorable findings.
- Do not rerun, filter, or redefine the experiment to improve the narrative.
- Do not claim generalization beyond this GPT-2 checkpoint, IRM architecture,
  dataset, signal encoding, generation configuration, or embedding method.

## Detailed Implementation Description

Create an article-ready experiment report in the repository documentation and a
figure/table specification that can be transferred to the article source. Use the
following narrative order.

### Methods Content

1. **Research objective and hypothesis:** the one-hot-trained IRM may extrapolate
   compositionally, exhibit crisis dominance, saturate, or degenerate when
   several binary signals are active.
2. **Question panel:** provenance from the audited held-out generated-question
   CSV, deterministic selection, 20 questions per source crisis, and absence from
   training questions.
3. **Factorial intervention:** all 32 binary vectors, 100 repeated questions per
   vector, fixed signal order, and counts `1,5,10,10,5,1` by cardinality.
4. **Generation:** exact base model, IRM checkpoint, injection layers,
   deterministic decoding, token limit, device, software revision, and seed.
5. **Embedding analysis:** exact frozen anchors, embedding model/version,
   preprocessing, cosine formulas, primary and secondary outcomes.
6. **Statistics:** question as the repeated-measure unit, confidence interval
   method, multiple-comparison control, missing-data handling, and separation of
   confirmatory from exploratory analysis.

### Required Results Displays

Prepare these displays from fixed analysis outputs:

- **Figure 1 — Experimental design:** 100-question balanced panel crossed with
  the 32-vector Boolean lattice, producing paired base and IRM responses and five
  label similarities.
- **Figure 2 — Cardinality dose-response:** active-label gain and selectivity
  margin for `k=0..5`, showing question-level uncertainty and not only bars.
- **Figure 3 — Signal-specific steering heatmap:** rows are exact signal
  combinations, columns are five crisis-label similarities, displayed as paired
  IRM-minus-base effects with sample counts.
- **Figure 4 — Dominance and composition:** dominance frequency or entropy by
  active count alongside centroid-versus-nearest-constituent similarity.
- **Figure 5 — Utility/failure trade-off:** crisis steering against question
  relevance, repetition, or fluency so stronger label association cannot hide
  degraded answers.
- **Table 1 — Dataset and design audit:** question counts, source categories,
  combination counts, generation completeness, and exclusions.
- **Table 2 — Primary statistical results:** effect estimates, confidence
  intervals, corrected significance values where used, and standardized effects.
- **Table 3 — Robustness and failure analysis:** bare-label sensitivity analysis,
  zero/full activation, source-included versus source-excluded conditions, and
  degeneration rates.

Use color and ordering consistently with the configured crisis-signal order.
Every caption must state the unit of analysis, sample size, uncertainty summary,
and whether the result was confirmatory or exploratory. Provide machine-readable
source data for each display or record the external path and revision containing
it.

### Results and Discussion Content

Lead with the primary active-label gain and selectivity results. Then report
cardinality, individual-label heterogeneity, dominance, composition/interference,
conflicting source context, zero/full activation, and utility checks. Include
representative responses selected by a declared quantitative rule rather than
manual preference.

Discuss at minimum these alternative explanations and limitations:

- binary cardinality and signal-vector norm are confounded;
- embedding similarity to labels can reward superficial label mention;
- generated questions lack reference answers and may depend on missing source
  context;
- questions are reused across conditions, requiring paired analysis;
- the 100-question panel and especially its 20 flood questions limit population
  coverage;
- only one base model, IRM checkpoint, architecture, seed, and decoding policy
  are tested;
- the IRM was never trained on zero or multi-active combinations, so the study
  characterizes out-of-distribution behavior rather than expected performance;
- semantic steering is not equivalent to correctness, usefulness, safety, or
  causal mechanistic understanding.

```text
validated artifacts and preregistered outcomes
  -> frozen statistical tables
  -> figures generated from the same row-level results
  -> methods and results with exact counts
  -> discussion of dominance, composition, failures, and limitations
  -> reproducibility checklist and article-source handoff
```

## Expected Error Behavior

- Missing provenance, unresolved count mismatches, absent primary outcomes, or
  figures unsupported by machine-readable data blocks completion.
- Selectively omitted conditions, labels, null results, or failure cases must be
  restored before acceptance.
- Captions without analysis units, counts, or uncertainty definitions are
  incomplete.
- Any statement that exceeds the measured construct must be narrowed or supported
  by an additional validated measure.

## Validation Steps and Acceptance Criteria

1. Reconcile every reported number and display with the frozen Task 3 outputs.
2. Verify all 32 conditions and five crisis labels appear in the full results or
   are covered by an explicitly declared aggregate.
3. Verify figure source data, ordering, colors, captions, sample sizes, and
   confidence interval definitions.
4. Complete a reproducibility checklist covering data, code revisions,
   configuration, checkpoint identity, anchors, embedding model, environment,
   commands, seeds, and exclusions.
5. Update `docs/gpt2_crisis_experiment.md` or add a focused article-results
   document linked from it; keep current-system documentation synchronized.
6. Inspect the documentation and artifact diff for Task 4 scope only and leave
   all changes unstaged.

The task is accepted only when another researcher can reconstruct the experiment
and every article claim from the recorded artifacts, methods, and source data.
