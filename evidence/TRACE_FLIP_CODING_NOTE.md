# Exploratory coding of MultiHopRAG answer-flip cases

## Scope and selection

This file documents a first-pass review of the 22 MultiHopRAG questions whose exact-match outcome changed between `rules_only` and `check_all_noreplan`: 11 answers changed from incorrect to correct (`fixed`) and 11 changed from correct to incorrect (`damaged`). The cases were selected because their final answer changed; they are not a random sample of the 221 joins and cannot estimate failure prevalence.

For each case, the root-join record was inspected in `merge_traces_effective_final_pass.txt`, with the `rules_only` and `check_all_noreplan` root artifacts compared. Parent artifacts, verifier reasons, evidence-audit entries and, where available, the source excerpts in `manual_join_annotation_REQUIRED.txt` were used to assign one primary explanatory label. A few cases have only trace-level evidence and are marked medium confidence.

## Five primary failure categories

- `producer_falsehood`: a question-relevant factual assertion already present in an input artifact is contradicted by the available source evidence.
- `contradiction`: two question-relevant assertions conflict about the same entity, time and scope.
- `missing_context`: a relevant source fact, parent artifact, or necessary qualifier is omitted or unavailable at the merge.
- `composition_mismatch`: the merge introduces a misleading relationship, attribution, entity association or temporal/scope combination from otherwise individually supported inputs.
- `plan_defect`: the DAG or its planned comparison uses the wrong sources, omits a required source, or frames a comparison that the supplied evidence cannot answer.

One additional case is labelled `metric_only`: the answer's meaning is unchanged but exact match changes because two names are reversed. This is not one of the five failure types.

## Provisional primary-label counts

| Primary label | Cases |
|---|---:|
| Missing context | 14 |
| Composition mismatch | 4 |
| Plan defect | 3 |
| Producer falsehood | 0 |
| Contradiction | 0 |
| Metric-only (outside taxonomy) | 1 |
| **Total** | **22** |

## Annotation status and limitations

This is a single AI-assisted exploratory coding pass, not a human annotation and not an independently adjudicated gold-label set. The CSV therefore records `review_status=provisional; author review required`. It should not be described as human-generated or used as a prevalence estimate. Before submission, the author should review the 22 rationales against the original source excerpts and change any labels that are not supported. If the author performs and records that review, the method and annotator description should be updated to match the actual procedure.

The original 160-join blinded human-annotation protocol is separate. These 22 outcome-selected cases do not replace that protocol and do not support claims about the frequency of join failures across all 221 joins.
