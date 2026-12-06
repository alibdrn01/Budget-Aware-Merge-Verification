# Final Paper Guidelines Audit — Reviewer Revision

## Page and format requirements

| Requirement | Final status |
|---|---|
| Main paper between 6 and 10 pages | 10 pages, abstract through conclusion |
| Cover page | No standalone cover; title, author and affiliation appear compactly at the top of page 1 |
| References excluded from main-text count | 2 IEEE reference pages follow the main text |
| 11 pt font | `article` class uses 11 pt |
| Margins between 0.75 and 1 inch | 0.80 inch on all sides |
| Abstract 150–250 words | 220 words |
| Related Work 0.75–1.25 pages | Approximately 344 words; organized around decomposition, routing, verification/recovery and diagnostics |
| Discussion 0.75–1.25 pages | Approximately 300 words; includes baseline interpretation, answer-flip coding, concrete MultiHopRAG/GSM8K failures and limitations |
| Numbered sections and consistent notation | Checked; node set, verifier function and paired difference use distinct notation |
| Figures and tables | Every figure and table is referenced in the text; Figure 3 now uses “VeriMAP-inspired” consistently |
| References | IEEE style; all 20 cited entries have clickable official, DOI or preprint links |

## Required scientific changes

- The abstract and conclusion lead with the rules-only comparison, not the expected saving against exhaustive checking.
- The paper states that no non-random verification policy exceeds rules-only; the three random seeds are reported separately (64%, 62%, 67%; mean 64.33%).
- The combined selector's 1.57x token cost and one-point lower accuracy relative to rules-only are explicit.
- The 91.4% unknown-verdict rate (202/221) and 202 unverified merge repairs are reported.
- The 99% selector/structure-only selection overlap appears in Results and explains the P1 null.
- The full-context 41% control is explained using its 2,100-character per-document excerpt cap and lack of source-level extraction/merge. The 40-token answer cap was not reached; excerpt omission remains a possible, unisolated cause.
- A paired no-verification-versus-full-context control is reported: +23 pp (64% vs 41%), 25 wins, 2 losses, 73 ties, 95% interval [14, 32] pp, sign-flip p=0.00005; exploratory and outside P1–P3.
- The GSM8K direct-LLM versus DAG-calculator comparison is paired: +16 pp, 9 wins, 1 loss, 40 ties, 95% paired-bootstrap interval [4, 28] pp and unadjusted sign-flip p=0.021; exploratory and outside P1–P3.
- GSM8K expression-construction failures are illustrated with `test_0660`, `test_0950` and `test_0162`; a MultiHopRAG repair regression is illustrated with `mhr_01680`.
- Verification and recovery are explicitly separated. Rules-only, exhaustive confirmed-only and exhaustive repair-on-unknown all retain 65% accuracy while costs rise; confirmed-only makes one repair after one incompatible verdict, while repair-on-unknown makes 202 unverified repairs.
- The 22 answer-flip cases receive a provisional AI-assisted exploratory first-pass coding: 14 missing-context, 4 composition-mismatch, 3 plan-defect, 0 producer-falsehood and 0 contradiction labels; one case is metric-only. The CSV and coding note disclose that this is not independent human annotation or a prevalence estimate.
- The four-document subgroup is qualified: all 21 four-document cases are inference questions, unlike the mixed question types in the three-document group.
- The power limitation is stated: with N=100 and observed intervals of roughly 6–9 pp around zero, small effects are difficult to resolve.
- GSM8K primary comparisons report zero discordant pairs rather than degenerate [0,0] intervals.
- Dataset filtering accounts for 2,556 initial QA rows: 1,079 evidence-count exclusions, 301 question-type exclusions, 90 further rows failing the post-resolution three-unique-document guard, and 1,086 retained.
- VeriMAP naming is consistent; the baseline is clearly described as an internal reconstruction, not the official implementation.
- Scope limitations are consolidated in one “What we do not claim” paragraph.

## Offline robustness checks (no model calls)

- Re-scored all archived MultiHopRAG predictions against gold answers using exact match, token F1 and lenient whole-answer containment; recomputed values match the archived metric columns.
- Recomputed P1–P3 under F1 and lenient match; conclusions remain unchanged.
- Evaluated MultiHopRAG subgroups by document count and question type, plus the GSM8K multi-join subgroup.
- Reported the three random-selector seeds separately and per-question positive/negative differences.
- Added the paired no-verification versus full-context comparison.
- Reconstructed all six selector features for the 221 archived joins; derived local- and merge-risk values match saved selector components to numerical precision.
- Perturbed selector weights by ±0.2, varied exposure, removed cost and removed exposure. Weight variants preserve 97–100% of realized choices; removing exposure preserves 96%.
- No verifier rerun, new prompt, temperature variation, model variation or GPU experiment was performed. These remain stated limitations.

## Prompt, schema and reproducibility material

- Appendix A.1 reproducibility record is retained.
- Appendix A.2 contains full MultiHopRAG and GSM8K verifier prompt templates and verdict schemas, including compatibility-disabled variants.
- The MultiHopRAG checkpoint remains described as retrospectively inferred, not directly recorded.
- Historical raw traces, per-case results, response caches, manifests and runtime records remain in the historical evidence archive.
- `evidence/trace_flip_annotations.csv` and `evidence/TRACE_FLIP_CODING_NOTE.md` document the provisional 22-case coding and its limitations.

## Final compiled PDF

- 15 pages total.
- Pages 1–10: main paper, including the compact title block on page 1.
- Pages 11–12: IEEE references.
- Pages 13–15: reproducibility appendix and full verifier prompts/schemas.
- No standalone cover page is included.
