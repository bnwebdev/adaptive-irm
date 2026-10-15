# Crisis IRM Target-Count Ablation Record

## Status and Purpose

Preparation only. Configurations and the execution plan exist; no new training,
inference, or semantic evaluation results have been produced. This document is
the durable record for the target-count optimization experiment and the source
for a later optimization article. Update it after each approved task with actual
evidence; never replace missing results with estimates.

The question is how much adaptive IRM target-block count can be reduced while
retaining semantic steering on the five-signal crisis task. The primary sweep
uses 2, 4, 6, 8, 10, and 12 spaced or all-layer targets. At six targets,
early, late, and spaced placements separate placement from count.

## Fixed Comparison Method

- Train every variant independently from the same frozen GPT-2 base checkpoint,
  with the same prepared crisis splits, five-signal order, seed, and optimization
  settings. Verify that the 12-target baseline uses compatible code and data;
  retrain it if its provenance cannot establish this.
- Reuse the balanced `datasets/crisis/multi_signal_edge_input.csv` panel and its
  manifest: 100 unique held-out questions, 20 per crisis, crossed with all 32
  binary signal vectors. Each variant produces 3,200 paired BASE/IRM rows.
- Follow the reproduced semantic-center method in
  `../../articles/multi-signal-validation/article.md`, using the same
  Qwen3-Embedding-0.6B version and five fixed short-label crisis centers.
  Record the exact evaluator revision and center artifact checksums.
- For question `q`, signal condition `s`, and crisis center `j`, compute
  `C(q,s,j) = cosine(embed(IRM(q,s)), center(j))`. Signal-specific effect is
  `E(q,s,j) = C(q,s,j) - C(q,zero,j)` using the same variant and question.
  Selective steering is mean active-center `E` minus mean inactive-center `E`.
  Average conditions within question before averaging questions; compare
  variants with the 12-target baseline on paired questions.
- The 500 one-signal and 1,000 two-signal rows are repeated conditions on the
  same 100 questions. The full panel also has 1,000 three-signal and 500
  four-signal rows, plus 100 zero-signal and 100 all-signal rows.
- Review fluency and question relevance separately. Crisis-label similarity
  measures steering and cannot establish answer correctness or usefulness.

## Artifact and Provenance Register

Add one row per completed variant. Preserve the full output CSV and row-level
response-to-center similarity data alongside the aggregate tables. Include
checksums so the article's numbers can be traced to immutable inputs and
outputs. Record `unavailable` explicitly for any missing measurement.

| Variant | Code commit | Config path and checksum | Base checkpoint checksum | Split/input checksums | Selected IRM checkpoint and checksum | Training log | Panel CSV and checksum | Row-level metric artifact and checksum | Evaluator revision/model/center checksums |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 all-layer baseline | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 2 spaced | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 4 spaced | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 6 spaced | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 6 early | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 6 late | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 8 spaced | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 10 spaced | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

Keep commands, execution device, run date, completion status, checkpoint
selection rule, and validation logs with each artifact. If large model files or
row-level outputs live outside this repository, record their durable location,
owner, checksum, and retrieval method here. A local-only path is insufficient
for an article source.

## Results for the Optimization Article

Populate only from validated artifacts. Use exact values before any rounded
display and state units and aggregation rules in the caption.

| Variant | Targets | Exact validation loss | Trainable parameters | Training time | Peak accelerator memory | One-signal selective steering and uncertainty | Change from 12 targets | Fluency/relevance review |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 all-layer baseline | 0–11 | Pending | Pending | Pending | Pending | Pending | Reference | Pending |
| 2 spaced | 0, 11 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 4 spaced | 0, 4, 7, 11 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 6 spaced | 0, 2, 4, 7, 9, 11 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 6 early | 0–5 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 6 late | 6–11 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 8 spaced | 0, 2, 3, 5, 6, 8, 9, 11 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| 10 spaced | 0, 1, 2, 4, 5, 6, 7, 9, 10, 11 | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

Also retain the per-signal one-hot results, cardinality curve for zero through
five active signals, six-target placement comparison, paired uncertainty
estimates, fixed-rule response examples, observed failures, and methodological
limitations. Keep the raw and row-level artifacts even after figures are made;
figures and averages alone cannot reproduce the article comparison.

## Execution Handoff

The approved task sequence and acceptance criteria are in
`plans/crisis_irm_target_count_ablation.md` and
`tasks/crisis_irm_target_count_ablation/`. `status.md` tracks task state.
