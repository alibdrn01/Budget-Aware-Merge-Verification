# Budget-Aware Merge Verification in LLM Reasoning Systems

This repository contains the research-paper source, supplementary implementation materials and archived experimental evidence.

## Main paper

- `main.pdf` — compiled paper; the title and author block appear at the top of page 1.
- `main.tex` — complete LaTeX source.
- `references.bib` and `ieee_references.tex` — bibliography sources; every cited reference has a publisher, DOI or preprint link.
- `figures/` — figures included by the LaTeX source (`cost_accuracy.pdf`, `budget_sensitivity.pdf`).

The main paper is 10 pages, from the title and abstract through the conclusion. Two IEEE reference pages and a three-page reproducibility and prompt appendix follow, for 15 pages in total.

## Supplement and evidence

- `supplement/notebooks/` — saved implementation notebooks.
- `supplement/source/` — cleaned implementation source and the offline robustness-analysis script.
- `supplement/prompts/`, `supplement/schemas/` and `supplement/configs/` — prompt templates, structured-output schemas and experiment configurations.
- `evidence/Merge_Verification_Historical_Evidence.zip` — archived per-case results, merge traces, response caches, manifests and runtime records.
- `evidence/offline_robustness_results.csv` — paired tests, metric sensitivity, subgroup and control comparisons.
- `evidence/selector_weight_sensitivity.csv` — offline selector-rank perturbation results.
- `evidence/reconstructed_selector_features.csv` — reconstructed features for the 221 candidate joins.
- `evidence/trace_flip_annotations.csv` — labels and rationales for the 22 answer-flip cases.
- `evidence/TRACE_FLIP_CODING_NOTE.md` — label definitions, selection procedure and limitations.

## Answer-flip labels

The 22 answer-flip cases were labelled by the author, who inspected the archived root-join traces and source excerpts for every case. An initial AI-assisted draft coding (ChatGPT) was used as a starting point; every final label and rationale was checked, and where necessary changed, by the author. These are single-annotator, outcome-selected labels, not independent gold annotation or a prevalence estimate.

## Compile the paper

Use pdfLaTeX in Overleaf or locally. Compile `main.tex` twice so that cross-references and bibliography links resolve. The source uses the figures in `figures/` and the IEEE bibliography in `ieee_references.tex`.

## Reproduce the offline robustness checks

Extract `evidence/Merge_Verification_Historical_Evidence.zip` into the `evidence/` folder so that `evidence/historical/multihoprag/` and `evidence/historical/gsm8k/` are created. Install `pandas` and `numpy`, then run from the repository root:

```bash
python supplement/source/offline_robustness_analysis.py
```

The script re-scores archived predictions, computes paired tests and subgroup summaries, checks the reconstructed 221-join selector-feature table against the archived risk components, and tests weight perturbations. It makes no LLM calls and does not rerun either benchmark.

## Research repository

https://github.com/alibdrn01/Budget-Aware-Merge-Verification
