# Task 4: Analyze and Document the Target-Count Ablation

## Context

The sweep is useful only after semantic steering and resource costs are compared
on compatible runs and the same held-out questions. Reuse the established
multi-signal measurement method.

## Prerequisites and Scope Boundaries

- Task 3 must be done and this task explicitly approved. Read `AGENTS.md`,
  `plans/crisis_irm_target_count_ablation.md`, and the training and inference
  evidence in `docs/crisis_irm_target_count_ablation.md`.
- Use only validated results with matching dataset, objective, inference panel,
  embedding model, crisis centers, and baseline provenance. Report missing
  measurements explicitly. From this repository root, read
  `../articles/multi-signal-validation/article.md` and the sibling analysis
  implementation at `../irm-js/src/evaluate-irm/3_multi-signal-crisis-similarity/`;
  record its revision.
- Do not change checkpoints, regenerate selected responses, tune settings, or
  claim statistical certainty from a single seed.

## Detailed Implementation Description

Build a table for target count and placement with exact validation loss,
trainable parameter count, completed training time, peak accelerator memory
when available, and output paths. Compute changes relative to the 12-target
baseline using the same units and hardware. Separate six-target early, late,
and spaced placements so count and placement effects are not conflated.

Use Qwen3-Embedding-0.6B and the same five fixed short-label crisis embeddings
as the prior study. For each variant, question `q`, signal vector `s`, and
crisis center `j`, compute `C(q,s,j) = cosine(embed(IRM(q,s)), center(j))`.
The signal-specific effect is
`E(q,s,j) = C(q,s,j) - C(q,zero,j)`, where the zero response is from the same
variant and question. For each nonempty, non-full signal condition, calculate
mean `E` over active centers minus mean `E` over inactive centers. Average
conditions within each question before averaging questions. Report the
one-signal selective-steering result and the cardinality curve. The panel has
500 one-signal, 1,000 two-signal, 1,000 three-signal, and 500 four-signal rows
per variant; these are repeated conditions on 100 unique questions. Compare
each reduced-target result against the 12-target baseline by paired
question-level difference, with question-clustered uncertainty. Also report
raw IRM-minus-BASE center similarity as a secondary measure; it includes the
general zero-signal IRM shift and is not signal-specific.

Review held-out responses with a declared, repeatable rubric for fluency,
relevance to the question, and agreement with the supplied crisis signal.
Sample by a fixed rule across all five signals and apply the same selected
questions to every variant. Report per-signal findings, failures, and verbatim
examples with question identifiers. Treat response change or crisis-word use
as behavior evidence, not proof of answer quality. Do not infer fluency or
correctness from crisis-label cosine similarity.

```text
join run records by variant and panel rows by exact question and signals
verify shared baseline, embedding centers, and matching inputs
calculate resource and validation-loss changes
compute center similarities and per-question zero-signal-adjusted selectivity
compare each target variant with 12 targets using paired questions
apply one fixed response-review rubric to the same per-signal question set
summarize count sweep and six-target placement comparison separately
state smallest variant supported by the observed quality and cost evidence
```

## Expected Error Behavior

- Incompatible baseline, missing output, or unverifiable provenance prevents a
  definitive quality or efficiency conclusion.
- Missing timing or memory data is marked unavailable, not estimated.
- Mixed prompt sets or signal-order mismatches invalidate paired comparisons.

## Validation Steps and Acceptance Criteria

1. Audit every source row and metric against recorded artifacts.
2. Verify all 3,200 rows per variant, the 500/1,000/1,000/500 condition counts,
   embedding provenance, numerical comparisons, and per-signal sample selection.
3. Preserve full response CSVs and row-level cosine results with checksums,
   method and evaluator revision, and a durable retrieval path. Add methods,
   tables, representative examples, limitations, and a qualified conclusion
   to `docs/crisis_irm_target_count_ablation.md` for later article writing.
4. Mark this plan done only if all tasks are done; update `status.md` and
   inspect the final unstaged diff.

Accept only with a reproducible comparison that distinguishes target-count
effects from placement and states the practical evidence limits.
