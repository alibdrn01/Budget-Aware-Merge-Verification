# Supplementary Materials

This directory contains the implementation materials supporting the paper.

## Structure

- `notebooks/` — saved Kaggle implementation notebooks.
- `source/` — cleaned Python source, including the offline robustness-analysis script.
- `prompts/` — prompt templates used by the frozen implementations.
- `schemas/` — structured-output schemas.
- `configs/` — experiment configurations.

## Offline robustness analysis

The script `source/offline_robustness_analysis.py` recomputes the supplementary robustness checks from saved artifacts. It reads archived MultiHopRAG and GSM8K per-case results, MultiHopRAG merge traces and selector components, and the derived feature table for the 221 candidate joins.

Before running it, extract `evidence/Merge_Verification_Historical_Evidence.zip` into the `evidence/` directory so that `evidence/historical/multihoprag/` and `evidence/historical/gsm8k/` are present. Install `pandas` and `numpy`, then run:

```bash
python supplement/source/offline_robustness_analysis.py
```

The script writes:

- `evidence/offline_robustness_results.csv`
- `evidence/selector_weight_sensitivity.csv`
- `evidence/reconstructed_selector_features.csv`

It only reads archived predictions, gold answers, traces, feature components and sampling-frame artifacts. It does not load a language model, make API calls or rerun either experiment.

## Exploratory answer-flip coding

The case-level file `evidence/trace_flip_annotations.csv` records the labels for the 22 MultiHopRAG answer-flip cases, and `evidence/TRACE_FLIP_CODING_NOTE.md` defines the five labels and documents the selection procedure. The labels were assigned by the author, who inspected the archived root-join traces and source excerpts for every case. An initial AI-assisted draft coding (ChatGPT) was used as a starting point; every final label and rationale was checked, and where necessary changed, by the author. These are single-annotator, outcome-selected labels, not independent gold annotation or a prevalence estimate.

## Re-running the original experiments

The notebooks and source files document the frozen experiment configurations. The historical Kaggle execution environment and Hugging Face cache are unavailable, so the exact resolved MultiHopRAG checkpoint commit remains retrospectively inferred. The supplementary code preserves the original empty `MODEL_REVISION` setting rather than rewriting the historical run configuration.
