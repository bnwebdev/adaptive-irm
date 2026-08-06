# Task 3: Record External Semantic-Similarity Comparison

## Context

The paired output CSV will be analyzed in another repository to measure how much
base and IRM answers differ semantically, both overall and across the five crisis
categories. This repository should preserve the analysis contract and the supplied
results so the experiment is understandable later, without duplicating the other
repository's implementation.

## Prerequisites and Scope Boundaries

- Task 2 must be done and this task explicitly approved.
- Require the locally validated paired comparison CSV.
- The user owns semantic-similarity implementation and execution in the other
  repository and must provide the resulting metrics and enough method metadata to
  interpret them.
- Do not add embedding models, similarity dependencies, or analysis code here.
- Do not invent missing values, reinterpret similarity as correctness, or claim
  that response change alone proves improved crisis alignment.

## Detailed Implementation Description

Record the downstream analysis checklist before results arrive:

1. Read `question`, `base_response`, `irm_response`, and the five signal columns.
2. Assign each row to its active crisis category and reject non-one-hot rows.
3. Use one fixed semantic embedding model and version for both response columns.
4. Compute cosine similarity for each paired base/IRM response.
5. Convert similarity to semantic change as `1 - cosine_similarity`.
6. Report count, mean, median, standard deviation, and a confidence interval for
   semantic change overall and per crisis category.
7. Define the headline percentage explicitly, preferably
   `100 * mean(1 - cosine_similarity)`, and label it semantic change rather than
   quality improvement.
8. Retain the per-row metric artifact in the analysis repository so aggregates
   can be audited.

When the user provides results, capture the analysis repository/version, embedding
model/version, formula, sample counts, overall metric, per-category metrics, and
any excluded/error rows in `docs/gpt2_crisis_experiment.md`. Compare category
results cautiously given class imbalance, especially the small flood subset.

```python
external_rows = load_paired_comparison_csv()
validate_one_hot_category(external_rows)
base_embeddings = embed(external_rows.base_response, fixed_model_version)
irm_embeddings = embed(external_rows.irm_response, fixed_model_version)
pair_similarity = cosine_similarity(base_embeddings, irm_embeddings)
semantic_change = 1.0 - pair_similarity
report(overall_statistics(semantic_change))
report(grouped_statistics(semantic_change, crisis_category))
provide_results_and_method_metadata_to_this_repository()
```

## Expected Error Behavior

- Missing results, missing method/version metadata, mismatched sample counts, or
  unexplained excluded rows leaves the task incomplete.
- Invalid signal rows or missing responses must be reported by the external
  analysis, not silently discarded.
- Similarity values outside the mathematically expected cosine range or aggregate
  values inconsistent with the supplied counts require clarification.
- No percentage is described as improvement unless a separate validated quality
  metric supports that interpretation.

## Validation Steps and Acceptance Criteria

1. Confirm the supplied analysis used the validated Task 2 CSV.
2. Check that overall and per-category counts reconcile with the input artifact
   and any explicitly documented exclusions.
3. Verify that the reported percentage follows the recorded formula.
4. Record repository/version, embedding model/version, statistics, limitations,
   and the user's supplied results in `docs/gpt2_crisis_experiment.md`.
5. Inspect the documentation diff and leave all changes unstaged.

The task is accepted only when the user has provided auditable external results,
their counts and formula have been checked, and the experiment documentation
clearly distinguishes semantic change from response quality.
