# Offline robustness analysis

All calculations in this report use archived outputs. No LLM, API or GPU inference was run.

## Metric sensitivity

The script re-scores all 3,300 MultiHopRAG policy-result rows from the saved `prediction` and `gold_answer` fields. The recomputed exact match, token F1 and lenient whole-answer containment values match the archived metric columns. Under F1 and lenient containment, the P1–P3 effects remain small and all Holm-adjusted p-values remain 1.0:

| Test | Exact-match effect | Token-F1 effect | Lenient-match effect |
|---|---:|---:|---:|
| P1: combined vs three-seed random mean | -0.33 pp | -0.78 pp | -1.00 pp |
| P2: exhaustive no-replan vs rules-only | 0.00 pp | -0.56 pp | -2.00 pp |
| P3: compatibility vs no-compatibility | +2.00 pp | +2.00 pp | +2.00 pp |

## MultiHopRAG subgroups

- Three-document questions (N=79): combined 57.0%, random mean 57.4%, difference -0.42 pp.
- Four-document questions (N=21): combined and random mean both 90.5%, with 21 paired ties.
- Question-type differences (combined minus random mean): comparison -0.98 pp (N=34), inference +3.03 pp (N=33), temporal -3.03 pp (N=33).
- No-verification pipeline vs full-context: +23 pp (64% vs 41%), 25 wins, 2 losses and 73 ties; 95% paired-bootstrap interval [14, 32] pp; paired sign-flip p=0.00005. This is an exploratory direct-control comparison, not one of the preregistered P1–P3 tests.
- Full-context vs rules-only: -24 pp, 5 positive and 29 negative paired differences, 66 ties; this is a separate descriptive control comparison, not one of the preregistered P1–P3 tests.

## GSM8K paired comparisons

- Primary P1–P3: zero discordant pairs in each comparison; each has 50 ties.
- Direct LLM vs DAG calculator: +16 pp (88% vs 72%), 9 wins, 1 loss and 40 ties; 95% paired-bootstrap interval [4, 28] pp; paired sign-flip p=0.0212. This comparison is exploratory and outside the preregistered family.
- Multi-join subgroup (N=47): direct LLM 89.4% vs DAG calculator 72.3%, +17.02 pp; 9 wins, 1 loss and 37 ties; p=0.0222.

## Random-selector seed spread

| Seed | Exact match |
|---|---:|
| 2026 | 64% |
| 2027 | 62% |
| 2028 | 67% |
| Three-seed mean | 64.33% |

## Selector-weight sensitivity

The derived feature table contains novelty, uncertainty, overlap, coverage, descendant exposure and estimated cost for all 221 archived candidate joins. Reconstructed local- and merge-risk values match the saved selector components to numerical precision. It then re-ranks candidates while reusing the realized selector's deterministic tie-break draws.

- Novelty/uncertainty weights changed from 0.7/0.3 to 0.5/0.5 and 0.9/0.1: 100% selection agreement.
- Each merge-risk weight (0.5/0.25/0.25) perturbed by ±0.2, with remaining weights proportionally renormalized: 97–100% agreement.
- Exposure coefficient 0.8 or 1.2: 100% agreement; removing exposure: 96% agreement.
- Cost exponent 0.8 or 1.2, or removing cost: 100% agreement.

These are offline selection-ranking checks. They do not produce new accuracy results or establish that any alternative selector would improve task performance.

## Reproduce

Extract `Merge_Verification_Historical_Evidence.zip` into the project root, install `pandas` and `numpy`, then run `python supplement/source/offline_robustness_analysis.py`. The script writes the CSV outputs in this directory and makes no model calls.


## Exploratory answer-flip trace coding

The 22 questions whose exact-match outcome changed between rules-only and exhaustive repair-on-unknown comprise 11 fixes and 11 regressions. A single AI-assisted first-pass coding assigned one primary label per case: missing context 14, composition mismatch 4, plan defect 3, producer falsehood 0, contradiction 0; one additional case was metric-only because the same two names appeared in reverse order. Case-level rationales are in `trace_flip_annotations.csv`, with the coding scope and definitions in `TRACE_FLIP_CODING_NOTE.md`. This outcome-selected, AI-assisted coding is provisional, is not independent human annotation, and is not a prevalence estimate.

## Illustrative failure cases

- MultiHopRAG `mhr_01680`: the repaired root drops the CNBC artifact describing the FTC lawsuit and a seller's description of selling on Amazon as a "life-changing opportunity"; the final answer changes from correct `no` to incorrect `yes`.
- GSM8K `test_0660`: the expression uses the geese count in place of the sheep count; an operator-only repair with fixed literals cannot reach the gold answer 15.
- GSM8K `test_0950`: the generated expression divides the difference 45-30 by 2 and returns 7 rather than the gold 5.
- GSM8K `test_0162`: exponent syntax is outside the AST parser's supported grammar, leaving the expression arm without a numerical answer.
