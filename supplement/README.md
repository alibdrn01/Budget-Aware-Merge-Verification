# Budget-Aware Merge Verification — Implementation

**Ali Badran | Lebanese American University**

This repository accompanies my research paper on budget-aware semantic verification in decomposed LLM reasoning. It contains the MultiHopRAG and GSM8K final notebook implementations, prompt definitions, output schemas, configurations and experimental summaries.

## Repository structure

| Directory | Contents |
|---|---|
| `notebooks/` | MultiHopRAG V13.1.4 and GSM8K V14.2 final notebooks |
| `source/` | Python reference extracts in notebook cell order |
| `prompts/` | System messages, dynamic prompt constructors and relevant call sites |
| `schemas/` | Pydantic models and dynamic plan schema definitions |
| `configs/` | Experiment configuration cells |
| `../evidence/` | Archived numerical summaries, manifests and statistical tests |

The notebooks are the executable implementations. The Python extracts are intended for inspection rather than standalone execution. Prompt strings are unchanged from the final runs. The cleaned distribution removes Python comments and revises explanatory Markdown; the saved notebook outputs and executable logic are preserved. The untouched historical notebooks are retained separately in the original research archive. `SHA256SUMS.txt` identifies the cleaned notebooks, while `ORIGINAL_NOTEBOOK_SHA256SUMS.txt` records the original notebook hashes.

## Notebook reference map

Cell indices are zero-based.

| Component | MultiHopRAG | GSM8K |
|---|---:|---:|
| Configuration | 4 | 1 |
| Dependencies | 6 | 3 |
| Schemas | 8 | 5 |
| Backend and decoding | 10 | 7 |
| Dataset and sampling | 12 | 13 |
| Planning, extraction and validation | 14 | 9 |
| Merge, verification and prompt construction | 16 | 9 |
| Recovery and ablations | 20 | 9 |
| Execution and resume | 2, 24 | 15 |
| Statistical analysis and export | 26 | 17 |

## Environment

I use Kaggle with GPU and internet access for model and dataset downloads. Both implementations use Qwen2.5-7B-Instruct on one GPU with NF4 double quantization and FP16 computation. The dependency preflight specifies Transformers 4.57.3, huggingface-hub 0.36.2 and LM Format Enforcer 0.11.3; additional dependencies are defined in the notebooks. Use a fresh kernel and run cells in order. Saved outputs retain historical dependency conflict warnings; unrelated preinstalled packages may require isolation.

## Execution

### MultiHopRAG

Open `notebooks/v13-1-4-final-session-4.ipynb`. Session 4 resumes the first 90 completed test cases. Attach the previous Kaggle notebook output (`notebooke5bdb0fd97`) containing its cache and progress files before executing the checkpoint validation cell. The historical resume files are not part of this distribution. A fresh evaluation requires a different resume configuration and is not an exact replay of Session 4. Preserve the frozen settings and final-run guards.

### GSM8K

Open `notebooks/v14-2-math-gsm8k-final.ipynb`. The final evaluation requires the passing development confirmation report, `dev_confirm/dev_runtime_report.json`, supplied as a Kaggle input. That report is not included. Set `FINAL_DEV_REPORT` to the correct path and, for subsequent sessions, attach prior output and configure `RESUME_DIR`. Preserve the final-run guards and time limits.

## Experimental settings

The GSM8K base seed is 2026; the final test uses seed 2027. The 50 test identifiers can be reproduced with `random.Random(2027).sample(range(1319), 50)`. Random verification selection uses seeds 2026, 2027 and 2028. Both implementations use greedy decoding (`do_sample=False`), so temperature and top-p are not configured for sampling. No explicit input-context cap is set. GSM8K pins its model revision; MultiHopRAG leaves `MODEL_REVISION` empty.

## Reproducibility limitations

The original raw logs, response caches, MultiHopRAG prior-session progress and GSM8K confirmation report are not included. The archived summaries document the reported experiments, but the cleaned distribution has not been independently rerun on a GPU. The original notebook files and hashes remain the historical reference for the experiment.
