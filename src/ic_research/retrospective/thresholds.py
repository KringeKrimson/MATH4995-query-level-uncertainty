"""Paired two-sample uncertainty for the original Phase 5 numerical policies."""
from collections import defaultdict
from math import ceil
from time import perf_counter

import numpy as np

from .core import capture_data, keys
from .inputs import CAPTURES, PHASE5, load_json, read_csv, read_lines, sha, write_csv, write_json
from .statistics import DRAWS, TOL, interval, require

TARGETS = (.25, .50, .75)
MODES = ('fixed_cutoffs', 'estimated_cutoffs')
POLICIES = {'R0_at_R0': (0, 0), 'R2_at_R0': (1, 0), 'R2_at_R2': (1, 1), 'R0_at_R2': (0, 1)}
POLICY_CONTRASTS = {
    'transfer_minus_baseline': ('R0_at_R0', 'R2_at_R0'),
    'reanchored_minus_baseline': ('R0_at_R0', 'R2_at_R2'),
    'reanchored_minus_transfer': ('R2_at_R0', 'R2_at_R2'),
    'reverse_transfer_minus_R2_baseline': ('R2_at_R2', 'R0_at_R2'),
}
DEVELOPMENT_SEED = 4996
EVALUATION_SEED = 4997
BATCH = 64


def threshold(scores, target):
    index = scores.shape[-1] - ceil(target * scores.shape[-1])
    return np.partition(scores, index, axis=-1)[..., index]


def metrics(accepted, labels):
    n = accepted.sum(axis=-1)
    errors = (accepted & ~labels).sum(axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        risk = errors / n
    return dict(accepted=n, coverage=n / accepted.shape[-1], errors=errors, risk=risk)


def change(before, after, before_metrics, after_metrics):
    added = (after & ~before).sum(axis=-1)
    dropped = (before & ~after).sum(axis=-1)
    changed = (after != before).sum(axis=-1)
    size = np.abs(after_metrics['accepted'] - before_metrics['accepted'])
    swapped = 2 * np.minimum(added, dropped)
    require(np.array_equal(changed, size + swapped), 'Threshold membership identity failed')
    return {f'{key}_change': after_metrics[key] - before_metrics[key] for key in before_metrics} | dict(
        added=added, dropped=dropped, changed_membership=changed, size_difference=size, swap_memberships=swapped)


def evaluate(scores, labels, cutoffs):
    accepts = {name: scores[..., variant, :] >= np.expand_dims(cutoffs[..., fitted], axis=-1)
               for name, (variant, fitted) in POLICIES.items()}
    policies = {name: metrics(mask, labels) for name, mask in accepts.items()}
    contrasts = {name: change(accepts[a], accepts[b], policies[a], policies[b])
                 for name, (a, b) in POLICY_CONTRASTS.items()}
    return accepts, policies | contrasts


def threshold_fixtures():
    x = np.array([.5, .5, .5, .5])
    y = np.array([True, False, False, False])
    cutoff = threshold(x, .25)
    a = metrics(x >= cutoff, y)
    require(cutoff == .5 and a == {'accepted': 4, 'coverage': 1., 'errors': 3, 'risk': .75},
            'All-tied score fixture did not retain the boundary')
    a = metrics(x >= .6, y)
    require(a['accepted'] == a['errors'] == a['coverage'] == 0 and np.isnan(a['risk']),
            'Empty acceptance was not handled explicitly')
    a, b = np.array([1, 1, 0, 0], dtype=bool), np.array([0, 1, 1, 1], dtype=bool)
    report = change(a, b, metrics(a, y), metrics(b, y))
    require(report['changed_membership'] == 3 and report['size_difference'] == 1 and report['swap_memberships'] == 2,
            'Membership fixture failed')
    return dict(whole_tie=True, empty_acceptance=True, membership_decomposition=True)


def original_controls(y, eval_scores, dev, transfer_rows, selection_rows, model):
    checked = 0
    for target in TARGETS:
        cutoffs = threshold(dev, target)
        accepts, point = evaluate(eval_scores, y, cutoffs)
        for name, (read, fitted) in POLICIES.items():
            old, = [r for r in transfer_rows if r['model'] == model and float(r['target_coverage']) == target
                    and r['threshold_source'] == f'R{2*fitted}' and r['evaluated_score'] == f'R{2*read}']
            results = point[name]
            require(int(old['accepted']) == results['accepted'] and int(old['errors']) == results['errors'] and
                    abs(float(old['threshold']) - cutoffs[fitted]) <= TOL and
                    abs(float(old['development_coverage']) - (dev[fitted] >= cutoffs[fitted]).mean()) <= TOL and
                    abs(float(old['coverage']) - results['coverage']) <= TOL and
                    abs(float(old['risk']) - results['risk']) <= TOL, 'Archived cutoff or policy count mismatch')
            correct_base = 'R0_at_R0' if fitted == 0 else 'R2_at_R2'
            difference = change(accepts[correct_base], accepts[name], point[correct_base], results)
            overlap = (accepts[correct_base] & accepts[name]).sum()
            union = (accepts[correct_base] | accepts[name]).sum()
            require(int(old['changed_decisions']) == difference['changed_membership'] and
                    int(old['added']) == difference['added'] and int(old['removed']) == difference['dropped'] and
                    abs(float(old['Jaccard']) - overlap / union) <= TOL and
                    abs(float(old['coverage_change_vs_same_threshold_source_score']) - difference['coverage_change']) <= TOL,
                    'Archived paired comparison counts mismatch')
            checked += 1
        old_overlap, = [r for r in selection_rows if r['model'] == model and float(r['target_coverage']) == target]
        a, b = accepts['R0_at_R0'], accepts['R2_at_R2']
        require(int(old_overlap['overlap']) == (a & b).sum() and int(old_overlap['changed_decisions']) == (a != b).sum() and
                int(old_overlap['R0_accepted']) == a.sum() and int(old_overlap['R2_accepted']) == b.sum() and
                abs(float(old_overlap['Jaccard']) - (a & b).sum() / (a | b).sum()) <= TOL, 'Archived reanchored overlap mismatch')
    return checked


def dataset(repo, cohort):
    name = cohort.replace('capture_', '')
    cfg = CAPTURES[name]
    path = repo / cfg['dev']
    freeze = load_json(repo / PHASE5 / 'summary.json')['unchanged_frozen_input_hashes']
    require(sha(path) == freeze[cfg['dev']], 'Development table hash mismatch')
    qwen = name == 'qwen3'
    rows = read_lines(path) if qwen else read_csv(path)
    cases = load_json(repo / cfg['manifest'])['assignments']
    dev = [r for r in cases if r['partition'] == 'development']
    test = [r for r in cases if r['partition'] == 'sealed_test']
    require(len(rows) == len(dev) == cfg['development'] and len(test) == 2000,
            'Development or evaluation sample size mismatch')
    require([x['question_id'] for x in dev] == [r['question_id'] for r in rows], 'Development record order mismatch')
    for key in ('question_id', 'component_id', 'question_sha256'):
        require(len({x[key] for x in dev + test}) == len(dev) + len(test), f'Development and evaluation {key} overlap')
    scores = np.array([[float(r['scientific_scores'][v]['ic'] if qwen else r[f'{v}_ic']) for r in rows]
                       for v in ('R0', 'R2')])
    require(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)), 'Development score range mismatch')
    return scores


def paired_draws(dev, test, y):
    dev_rng = np.random.Generator(np.random.PCG64(DEVELOPMENT_SEED))
    eval_rng = np.random.Generator(np.random.PCG64(EVALUATION_SEED))
    m, n = dev.shape[1], test.shape[1]
    for start in range(0, DRAWS, BATCH):
        b = min(BATCH, DRAWS - start)
        dev_indices = np.stack([dev_rng.choice(m, m, replace=True) for _ in range(b)])
        eval_indices = np.stack([eval_rng.choice(n, n, replace=True) for _ in range(b)])
        yield np.moveaxis(dev[:, dev_indices], 0, 1), np.moveaxis(test[:, eval_indices], 0, 1), y[eval_indices]


def threshold_uncertainty(repo, out):
    started = perf_counter()
    require(load_json(out / 'label_validation.json')['status'] == 'pass', 'Complete first optional extension before threshold work')
    transfer = read_csv(repo / PHASE5 / 'threshold_transfer.csv')
    reanchored = read_csv(repo / PHASE5 / 'reanchored_selection.csv')
    fixtures = threshold_fixtures()
    all_rows, cutoff_rows, receipts = [], [], []
    for meta, data in capture_data(out):
        y = data['labels']
        dev = dataset(repo, meta['cohort'])
        test = np.stack([data['I_R0'], data['I_R2']])
        archived_model = 'Phi' if meta['cohort'] == 'capture_phi' else 'Qwen'
        count = original_controls(y, test, dev, transfer, reanchored, archived_model)
        observed_cutoffs = {q: threshold(dev, q) for q in TARGETS}
        observed = {q: evaluate(test, y, t)[1] for q, t in observed_cutoffs.items()}
        draws = defaultdict(list)
        cutoffs = defaultdict(list)
        for sampled_dev, sampled_test, sampled_y in paired_draws(dev, test, y):
            for target in TARGETS:
                fitted = threshold(sampled_dev, target)
                for i, readout in enumerate(('R0', 'R2')):
                    cutoffs[target, readout, 'threshold'].append(fitted[:, i])
                    cutoffs[target, readout, 'development_coverage'].append(
                        (sampled_dev[:, i, :] >= fitted[:, i, None]).mean(axis=1))
                for mode, current in zip(MODES, (observed_cutoffs[target], fitted)):
                    _, estimates = evaluate(sampled_test, sampled_y, current)
                    for policy, results in estimates.items():
                        for estimand, values in results.items():
                            draws[target, mode, policy, estimand].append(values)
        for (target, mode, policy, estimand), values in draws.items():
            point = float(observed[target][policy][estimand])
            all_rows.append(keys(meta) | dict(target=target, policy_or_contrast=policy, estimand=estimand,
                                             observed=point if np.isfinite(point) else None, uncertainty_regime=mode,
                                             **interval(np.concatenate(values))))
        for (target, readout, estimand), values in cutoffs.items():
            i = 0 if readout == 'R0' else 1
            point = observed_cutoffs[target][i]
            if estimand == 'development_coverage':
                point = (dev[i] >= point).mean()
            cutoff_rows.append(keys(meta) | dict(target=target, readout=readout, m_dev=dev.shape[-1], estimand=estimand,
                                                observed=float(point), **interval(np.concatenate(values))))
        receipts.append(keys(meta) | dict(archived_policy_cells=count, all_three_targets=True,
                                          unique_and_disjoint_dev_eval=True, same_evaluation_draws_for_both_modes=True,
                                          membership_identity_every_draw=True))
        print(f"Threshold uncertainty: {meta['cohort']}", flush=True)
    write_csv(out / 'threshold_uncertainty.csv', all_rows)
    write_csv(out / 'threshold_cutoffs.csv', cutoff_rows)
    write_json(out / 'threshold_validation.json', dict(status='pass', synthetic=fixtures, cohorts=receipts,
                                                       development_seed=DEVELOPMENT_SEED, evaluation_seed=EVALUATION_SEED,
                                                       draws=DRAWS, seconds=perf_counter() - started))
