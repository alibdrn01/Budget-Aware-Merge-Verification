from pathlib import Path
from collections import Counter
import hashlib
import json
import random
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MHR = ROOT / 'evidence' / 'historical' / 'multihoprag'
GSM = ROOT / 'evidence' / 'historical' / 'gsm8k'
EVIDENCE = ROOT / 'evidence'
SEED = 2026
STOP = set('the and for this that who what which where why when how into about with within from does have has were was are was by of in at on after before more other than'.split())


def normalized(text):
    text = re.sub(r'[^a-z0-9 ]', ' ', str(text).strip().lower())
    return ' '.join(token for token in text.split() if token not in ('a', 'an', 'the'))


def canonical(text):
    text = normalized(text)
    match = re.match(r'^(yes|no)\b', text)
    return match.group(1) if match else text


def exact_match(prediction, gold):
    return int(canonical(prediction) == canonical(gold))


def lenient_match(prediction, gold):
    pred, target = canonical(prediction), canonical(gold)
    if not target:
        return 0
    if target in ('yes', 'no'):
        return int(pred == target)
    return int(re.search(r'\b' + re.escape(target) + r'\b', pred) is not None)


def token_f1(prediction, gold):
    pred, target = normalized(prediction).split(), normalized(gold).split()
    if not pred or not target:
        return float(pred == target)
    common = sum((Counter(pred) & Counter(target)).values())
    return 2 * common / (len(pred) + len(target)) if common else 0.0


def words(text):
    return {word for word in re.findall(r'[a-z0-9]+', str(text).lower()) if len(word) > 2 and word not in STOP}


def paired_stats(left, right, seed, permutations, bootstraps):
    delta = (left - right).dropna().to_numpy(dtype=float)
    observed = abs(delta.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(permutations, len(delta)))
    p_value = (1 + np.sum(np.abs((signs * delta).mean(axis=1)) >= observed - 1e-12)) / (permutations + 1)
    rng = np.random.default_rng(SEED)
    samples = delta[rng.integers(0, len(delta), size=(bootstraps, len(delta)))].mean(axis=1)
    return {
        'n': len(delta),
        'delta_pp': 100 * delta.mean(),
        'ci95_low_pp': 100 * np.quantile(samples, 0.025),
        'ci95_high_pp': 100 * np.quantile(samples, 0.975),
        'p_raw': float(p_value),
        'positive': int((delta > 0).sum()),
        'negative': int((delta < 0).sum()),
        'ties': int((delta == 0).sum())
    }


def holm_adjust(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def selector_agreement(features, actual, name, score):
    data = features.copy()
    data['score'] = np.asarray(score)
    selected = {}
    for case_id, group in data.groupby('case_id', sort=False):
        group = group.copy()
        rng = random.Random(int(digest(SEED, case_id, 'sel_combined', 0)[:12], 16))
        group['tie'] = [rng.random() for _ in range(len(group))]
        selected[case_id] = group.sort_values(['score', 'tie'], ascending=[False, False]).iloc[0]['node']
    selected = pd.Series(selected)
    ids = actual.index.intersection(selected.index)
    return {
        'variant': name,
        'n_questions': len(ids),
        'same_pick': int((selected.loc[ids] == actual.loc[ids]).sum()),
        'agreement_pct': 100 * (selected.loc[ids] == actual.loc[ids]).mean()
    }


def main():
    mhr = pd.read_csv(MHR / 'per_case_results.txt')
    gsm = pd.read_csv(GSM / 'per_case_results.txt')
    traces = pd.read_csv(MHR / 'merge_traces_effective_final_pass.txt')
    components = pd.read_csv(MHR / 'selection_components.txt')
    features = pd.read_csv(EVIDENCE / 'reconstructed_selector_features.csv')

    for column, scorer in [('exact_match', exact_match), ('f1', token_f1), ('lenient_match', lenient_match)]:
        rescored = [scorer(prediction, gold) for prediction, gold in zip(mhr['prediction'], mhr['gold_answer'])]
        if not np.allclose(rescored, mhr[column].to_numpy(dtype=float)):
            raise ValueError(f'Rescored {column} differs from archived values')

    rows = []
    for metric in ('exact_match', 'f1', 'lenient_match'):
        combined = mhr[(mhr.policy == 'sel_combined') & np.isclose(mhr.fraction.astype(float), 0.5)].set_index('case_id')[metric]
        random_mean = mhr[(mhr.policy == 'sel_random') & np.isclose(mhr.fraction.astype(float), 0.5)].groupby('case_id')[metric].mean()
        exhaustive = mhr[mhr.policy == 'check_all_noreplan'].set_index('case_id')[metric]
        rules = mhr[mhr.policy == 'rules_only'].set_index('case_id')[metric]
        no_compat = mhr[mhr.policy == 'check_all_noreplan_nocompat'].set_index('case_id')[metric]
        for test, left, right in [('P1', combined, random_mean), ('P2', exhaustive, rules), ('P3', exhaustive, no_compat)]:
            rows.append({'benchmark': 'MultiHopRAG', 'analysis': f'{test}_{metric}', **paired_stats(left, right, SEED + 7, 20000, 1500)})

    rules_meta = mhr[mhr.policy == 'rules_only'].set_index('case_id')[['n_documents', 'question_type']]
    combined = mhr[(mhr.policy == 'sel_combined') & np.isclose(mhr.fraction.astype(float), 0.5)].set_index('case_id')
    random_mean = mhr[(mhr.policy == 'sel_random') & np.isclose(mhr.fraction.astype(float), 0.5)].groupby('case_id').exact_match.mean()
    for label, mask in [
        ('three_document', rules_meta.n_documents == 3),
        ('four_document', rules_meta.n_documents == 4),
        ('comparison', rules_meta.question_type == 'comparison_query'),
        ('inference', rules_meta.question_type == 'inference_query'),
        ('temporal', rules_meta.question_type == 'temporal_query')
    ]:
        ids = rules_meta.index[mask]
        rows.append({'benchmark': 'MultiHopRAG', 'analysis': label, **paired_stats(combined.loc[ids, 'exact_match'], random_mean.loc[ids], SEED + 7, 20000, 1500)})

    full_context = mhr[mhr.policy == 'full_context'].set_index('case_id').exact_match
    no_verify = mhr[mhr.policy == 'no_verify'].set_index('case_id').exact_match
    rules = mhr[mhr.policy == 'rules_only'].set_index('case_id').exact_match
    rows.append({'benchmark': 'MultiHopRAG', 'analysis': 'no_verify_vs_full_context', **paired_stats(no_verify, full_context, SEED + 7, 20000, 1500)})
    rows.append({'benchmark': 'MultiHopRAG', 'analysis': 'full_context_vs_rules_only', **paired_stats(full_context, rules, SEED + 7, 20000, 1500)})

    for seed in (2026, 2027, 2028):
        arm = mhr[(mhr.policy == 'sel_random') & np.isclose(mhr.fraction.astype(float), 0.5) & (mhr.selection_seed == seed)]
        rows.append({'benchmark': 'MultiHopRAG', 'analysis': f'random_seed_{seed}', 'n': len(arm), 'accuracy_pct': 100 * arm.exact_match.mean()})

    gsm_wide = gsm.pivot(index='case_id', columns='arm', values='correct')
    gsm_random = gsm_wide[['random_2026', 'random_2027', 'random_2028']].mean(axis=1)
    gsm_primary = [
        ('P1', gsm_wide['combined_50'], gsm_random),
        ('P2', gsm_wide['exhaustive'], gsm_wide['dag_calculator']),
        ('P3', gsm_wide['exhaustive'], gsm_wide['exhaustive_no_compat'])
    ]
    gsm_primary_rows = []
    for label, left, right in gsm_primary:
        result = paired_stats(left, right, SEED, 20000, 10000)
        row = {'benchmark': 'GSM8K', 'analysis': f'{label}_primary', **result}
        rows.append(row)
        gsm_primary_rows.append(row)

    for label, left, right, ids in [
        ('direct_llm_vs_dag', 'direct_llm', 'dag_calculator', gsm_wide.index),
        ('direct_llm_vs_dag_multi_join', 'direct_llm', 'dag_calculator', gsm[gsm.arm == 'dag_calculator'].query('n_joins >= 2').case_id)
    ]:
        ids = gsm_wide.index.intersection(ids)
        rows.append({'benchmark': 'GSM8K', 'analysis': label, **paired_stats(gsm_wide.loc[ids, left], gsm_wide.loc[ids, right], SEED, 20000, 10000)})

    for metric in ('exact_match', 'f1', 'lenient_match'):
        indexes = [i for i, row in enumerate(rows) if row['benchmark'] == 'MultiHopRAG' and row['analysis'].endswith(f'_{metric}') and row['analysis'].split('_')[0] in ('P1', 'P2', 'P3')]
        adjusted = holm_adjust([rows[i]['p_raw'] for i in indexes])
        for i, value in zip(indexes, adjusted):
            rows[i]['p_holm'] = float(value)
    gsm_indexes = [i for i, row in enumerate(rows) if row['benchmark'] == 'GSM8K' and row['analysis'] in ('P1_primary', 'P2_primary', 'P3_primary')]
    for i, value in zip(gsm_indexes, holm_adjust([rows[i]['p_raw'] for i in gsm_indexes])):
        rows[i]['p_holm'] = float(value)

    component_check = features.merge(components[['case_id', 'node', 'local_risk', 'merge_risk']], on=['case_id', 'node'], suffixes=('', '_saved'), validate='one_to_one')
    if not np.allclose(component_check.local_re, component_check.local_risk) or not np.allclose(component_check.merge_re, component_check.merge_risk):
        raise ValueError('Provided reconstructed features do not match archived selector components')
    actual_rows = traces[(traces.policy == 'sel_combined') & np.isclose(traces.fraction.astype(float), 0.5) & (traces.seed == SEED) & (traces.revision == 0) & (traces.pass_index == 0) & (traces.effective_final_pass == 1) & (traces.selected == 1)]
    actual = actual_rows.groupby('case_id').node.first()
    if len(actual) != 100:
        raise ValueError('Expected 100 realized combined-selector choices')

    variants = [selector_agreement(features, actual, 'baseline_reconstruction', features.merge_re * (1 + features.structure) / features.cost)]
    for weight in (0.5, 0.9):
        local = np.minimum(1, weight * features.novelty + (1 - weight) * features.uncertain)
        merge = np.minimum(1, 0.5 * local + 0.25 * (1 - features.shared) + 0.25 * (1 - features.coverage))
        variants.append(selector_agreement(features, actual, f'novelty_uncertainty_{weight:.1f}_{1-weight:.1f}', merge * (1 + features.structure) / features.cost))

    base_weights = np.array([0.5, 0.25, 0.25])
    labels = ('local_risk', 'non_overlap', 'non_coverage')
    for index, label in enumerate(labels):
        for delta in (-0.2, 0.2):
            weights = base_weights.copy()
            weights[index] += delta
            other = [j for j in range(3) if j != index]
            weights[other] = weights[other] / weights[other].sum() * (1 - weights[index])
            merge = np.minimum(1, weights[0] * features.local_re + weights[1] * (1 - features.shared) + weights[2] * (1 - features.coverage))
            variants.append(selector_agreement(features, actual, f'{label}_{weights[index]:.2f}', merge * (1 + features.structure) / features.cost))

    for alpha in (0.8, 1.2, 0.0):
        variants.append(selector_agreement(features, actual, f'exposure_{alpha:.1f}', features.merge_re * (1 + alpha * features.structure) / features.cost))
    for gamma in (0.8, 1.2, 0.0):
        variants.append(selector_agreement(features, actual, f'cost_exponent_{gamma:.1f}', features.merge_re * (1 + features.structure) / (features.cost ** gamma)))

    pd.DataFrame(rows).to_csv(EVIDENCE / 'offline_robustness_results.csv', index=False)
    pd.DataFrame(variants).to_csv(EVIDENCE / 'selector_weight_sensitivity.csv', index=False)
    print(f'Wrote offline robustness results: {len(rows)} rows')
    print(f'Wrote selector weight sensitivity: {len(variants)} variants')
    print('No model calls were made.')


if __name__ == '__main__':
    main()
