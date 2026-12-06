# Budget-Aware Merge Verification in LLM Reasoning Systems

This repository contains the research-paper source, supplementary implementation materials and archived experimental evidence.

## Main paper

- `main.pdf` — compiled paper with no standalone cover; the title and author block appear at the top of page 1.
- `main.tex` — complete LaTeX source.
- `references.bib` and `ieee_references.tex` — bibliography sources; every cited reference has a clickable publisher, DOI or preprint link.
- `figures/` — figures included by the LaTeX source. Figure 3 consistently labels the baseline “VeriMAP-inspired reconstruction.”

The main paper is 10 pages, from the title/abstract through the conclusion. There is no standalone cover page. Two IEEE reference pages and a three-page reproducibility/prompt appendix follow the main text. The PDF has 15 pages in total.

## Supplement and evidence

- `supplement/notebooks/` — saved implementation notebooks.
- `supplement/source/` — cleaned implementation source and the offline robustness-analysis script.
- `supplement/prompts/`, `supplement/schemas/` and `supplement/configs/` — prompt templates, structured-output schemas and experiment configurations.
- `evidence/Merge_Verification_Historical_Evidence.zip` — archived per-case results, merge traces, response caches, manifests and runtime records.
- `evidence/offline_robustness_results.csv` — paired tests, metric sensitivity, subgroup and control comparisons.
- `evidence/selector_weight_sensitivity.csv` — offline selector-rank perturbation results.
- `evidence/reconstructed_selector_features.csv` — reconstructed features for the 221 candidate joins.
- `evidence/trace_flip_annotations.csv` — provisional labels and rationales for the 22 answer-flip cases.
- `evidence/TRACE_FLIP_CODING_NOTE.md` — label definitions, selection procedure and annotation limitations.

The 22-case coding is a single AI-assisted exploratory pass, not independent human annotation and not a prevalence estimate. The case labels should be reviewed by the author before being represented as human annotations.

## Compile the paper

Use pdfLaTeX in Overleaf or locally. Compile `main.tex` twice so cross-references and bibliography links resolve. The source uses the figures in `figures/` and the manually ordered IEEE bibliography in `ieee_references.tex`.

## Reproduce the offline robustness checks

Extract `evidence/Merge_Verification_Historical_Evidence.zip` into the project root so that `evidence/historical/` is created. Install `pandas` and `numpy`, then run:

```bash
python supplement/source/offline_robustness_analysis.py
```

The script re-scores archived predictions, computes paired tests and subgroup summaries, checks the derived 221-join selector-feature table against archived risk components, and tests weight perturbations. It makes no LLM calls and does not rerun either benchmark.

## Research repository

https://github.com/alibdrn01/Budget-Aware-Merge-Verification
