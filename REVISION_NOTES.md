# Revision Notes — Reviewer Follow-up

## Main scientific changes

- Added the statement that none of the three preregistered paired tests in either benchmark is significant after Holm correction to the abstract.
- Added a paired offline control comparing the MultiHopRAG no-verification pipeline with full-context: +23 pp, 25 wins, 2 losses, 73 ties, 95% interval [14, 32] pp, p=0.00005 (exploratory).
- Explained why the full-context baseline may be low: one-shot integration of capped excerpts without source-level fact extraction or intermediate merges; the 40-token answer cap was not reached.
- Made verification and recovery separate decisions in Results. Rules-only, exhaustive confirmed-only and exhaustive repair-on-unknown retain 65% accuracy while costs increase. Confirmed-only makes one repair after one incompatible verdict; repair-on-unknown makes 202 unverified repairs.
- Added the MultiHopRAG damaged-answer case `mhr_01680`, where repair drops CNBC evidence and changes a correct `no` to an incorrect `yes`.
- Restored GSM8K failure cases `test_0660`, `test_0950` and `test_0162` in Discussion.
- Added a 22-case exploratory trace-coding summary and a separate CSV with case-level labels and rationales. The coding is explicitly disclosed as AI-assisted, provisional, not independent human annotation and not a prevalence estimate.
- Explained that the four-document subgroup contains only inference questions, so its higher accuracy is confounded by question-type composition.
- Reframed the Discussion around selector discrimination, verifier uncertainty, repair regressions and expression-construction failures.
- Rewrote the Conclusion to state the main limitation and one next step.

## De-duplication and consistency

- Removed the redundant direct-answer comparison row from the offline robustness table; the paired GSM8K direct-vs-DAG test remains in Results.
- Removed repeated headline numbers from the selector discussion.
- Replaced the Figure 3 label “VF-inspired” with “VeriMAP-inspired”.
- Removed the standalone cover page as requested; retained the title, subtitle, author and affiliation in a compact block at the top of page 1.
- Preserved the retrospective qualification for the MultiHopRAG model revision and the reproducibility appendix.
- Preserved clickable links for all 20 IEEE references.

## Offline analysis

- Updated `supplement/source/offline_robustness_analysis.py` to include the no-verification-versus-full-context paired comparison.
- Regenerated `evidence/offline_robustness_results.csv` and `evidence/selector_weight_sensitivity.csv` from archived outputs only.
- No model calls, prompt reruns, GPU experiments or new benchmark runs were performed.

## Compilation and length

- Compiled successfully with pdfLaTeX (two passes).
- Main paper: 10 pages (PDF pages 1–10, including the compact title block on page 1).
- No standalone cover page.
- IEEE references: 2 pages (PDF pages 11–12).
- Reproducibility appendix: 3 pages (PDF pages 13–15).
- Total PDF length: 15 pages.
