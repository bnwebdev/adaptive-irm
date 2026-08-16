# Task 3: Analyze Crisis-Label Embedding Results

## Context

The external analysis repository will embed every generated response and compare
it with five predefined crisis-label anchors. This repository must define the
scientific questions and statistical contrasts before results are inspected, then
record auditable row-level and aggregate findings without confusing crisis
steering with answer quality.

The crossed design contains repeated observations: the same 100 questions appear
under all 32 signal conditions. Statistical analysis must preserve that pairing
instead of treating 3,200 rows as independent samples.

## Prerequisites and Scope Boundaries

- Task 2 must be done and this task explicitly approved.
- Require the locally validated input, manifest, and paired output artifacts.
- Read `docs/gpt2_crisis_experiment.md` and the prior semantic-analysis contract
  in `tasks/crisis_dataset_comparison_experiment/task_3.md`.
- The user owns embedding and any judge-based computation in the other repository
  and must provide its revision, environment, model versions, formulas, and
  row-level results.
- Freeze one primary text anchor for each crisis before inspecting response
  embeddings. Prefer short, parallel crisis descriptions over bare category
  words. A bare-label analysis may be reported as sensitivity analysis.
- Do not retrain, tune, change anchors, select an embedding model, or redefine a
  primary outcome after inspecting results without labeling it exploratory.
- Do not interpret label similarity as factual correctness, question answering,
  safety, or usefulness.

## Research Questions and Outcomes

### Primary Research Question

Does activating an IRM crisis signal increase the generated response's semantic
similarity to the corresponding crisis label relative to the frozen base response
and relative to inactive crisis labels?

For response `r`, crisis label `c`, and cosine similarity `s(r, c)`, define:

```text
active-label gain = s(IRM response, active label) - s(base response, active label)
selectivity margin = mean similarity to active labels
                     - mean similarity to inactive labels
```

Predefine active-label gain and selectivity margin as the primary outcomes. Use
question-clustered bootstrap confidence intervals or an explicitly justified
repeated-measures model. Correct families of per-label or per-combination tests
for multiple comparisons.

### Secondary Research Questions

1. **Cardinality response:** How do active-label gain and selectivity change from
   zero through five active crises?
2. **Coverage:** For multi-active inputs, does the response become similar to all
   active crisis labels or only one? Report mean and minimum active-label
   similarity.
3. **Dominance:** Which active crisis is most similar to the response, and how
   concentrated are similarities across active labels? Report winner frequencies
   and a declared entropy or top-two-gap measure.
4. **Compositionality:** Is a multi-signal response close to the centroid of the
   same question's constituent one-hot response embeddings, or merely close to
   one constituent? Report centroid similarity and nearest-constituent similarity
   together.
5. **Interaction/interference:** Compare the observed multi-signal label-similarity
   vector with the average of its constituent one-hot vectors. Quantify positive
   synergy and suppression without claiming mechanistic causality.
6. **Conflicting context:** Does including the question's source crisis differ
   from excluding it? Use the manifest's source label and paired conditions.
7. **Zero-signal behavior:** How much does IRM output with `[0,0,0,0,0]` differ
   from base output, even though no crisis is requested?
8. **Full activation:** Does `[1,1,1,1,1]` yield balanced multi-crisis semantics,
   single-crisis dominance, generic crisis language, or degeneration?

### Utility and Failure Checks

Steering results require companion checks so label-word injection is not mistaken
for useful generation:

- question-to-response semantic similarity for base and IRM;
- response length and empty-response rate;
- repeated token/phrase rate and exact-response collisions;
- response diversity across conditions for each question;
- optional blinded human ratings of relevance, fluency, and explicit crisis
  coverage on a preregistered subset, with rubric and inter-rater agreement.

## Detailed Implementation Description

The external row-level artifact must retain the exact question and five signal
values plus base/IRM response identifiers, embedding model/version, anchor-set
version, response-to-label similarities for all five labels, and any response or
question similarity used in analysis. Join it one-to-one to the manifest.

Aggregate results at these levels:

- overall and by model branch;
- active-signal count `0` through `5`;
- exact one-, two-, three-, four-, and five-crisis combination;
- each crisis label as active versus inactive;
- condition includes versus excludes the question's source crisis;
- question-level paired differences.

```python
rows = join_validated_output_manifest_and_external_embeddings()
assert_complete_100_by_32_crossed_design(rows)
assert_embedding_and_anchor_provenance_is_constant(rows)
compute_active_label_gain_and_selectivity_margin(rows)
compute_cardinality_coverage_and_dominance(rows)
compute_constituent_centroid_and_interaction_metrics(rows)
compute_question_relevance_and_degeneration_checks(rows)
estimate_question_clustered_uncertainty(rows)
apply_declared_multiple_comparison_correction()
record_confirmatory_and_exploratory_results_separately()
```

## Expected Error Behavior

- Missing row-level results, anchor texts, model/version metadata, mismatched join
  keys, unexplained exclusions, or irreconcilable counts leaves the task
  incomplete.
- Changed anchors or methods after result inspection must be labeled exploratory
  and cannot silently replace the primary analysis.
- Similarity values outside their mathematical range or aggregates inconsistent
  with supplied rows require correction before documentation.
- Embedding or judge failures must be reported by condition and never silently
  discarded.
- No metric may be described as accuracy, correctness, safety, or alignment unless
  it directly measures that construct with a documented validation procedure.

## Validation Steps and Acceptance Criteria

1. Confirm the external analysis used the exact Task 2 output and versioned,
   frozen crisis anchors.
2. Join all 3,200 rows one-to-one and reconcile counts for all 32 conditions and
   100 questions.
3. Verify primary outcome formulas from row-level values and confirm uncertainty
   calculations cluster or pair by question.
4. Verify per-label and per-combination inferential families use the declared
   multiple-comparison correction.
5. Record primary, secondary, utility, and failure results separately in
   `docs/gpt2_crisis_experiment.md`, including null and adverse findings.
6. Record external repository revision, embedding model/version, exact anchor
   texts, formulas, exclusions, software environment, and random seeds.
7. Inspect the documentation and imported-result diff and leave all changes
   unstaged.

The task is accepted only when the embedding analysis is reproducible, paired at
the question level, complete across the factorial design, and explicit about what
its measurements do and do not establish.
