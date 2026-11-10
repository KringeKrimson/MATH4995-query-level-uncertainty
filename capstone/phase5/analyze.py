"""Bounded post-hoc CPU diagnostics. No model loading, inference, fitting or tuning."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STATUS = 'POST_HOC_EXPLORATORY_BOTH_PREVIOUSLY_UNSEALED_TESTS'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def table(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def ranks(x):
    order = np.argsort(x, kind='stable')
    z = x[order]
    first = np.r_[0, np.flatnonzero(z[1:] != z[:-1]) + 1]
    end = np.r_[first[1:], len(x)]
    result = np.empty(len(x))
    result[order] = np.repeat((first + end + 1) / 2, end - first)
    return result


def auc(y, score):
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        return None
    return float((ranks(score)[y].sum() - positive * (positive + 1) / 2) / (positive * negative))


def ordering(score, tie):
    return np.lexsort((tie, -score))


def risk_curve(y, score, tie):
    order = ordering(score, tie)
    errors = np.cumsum(~y[order])
    k = np.arange(1, len(y) + 1)
    risk = errors / k
    coverage = k / len(y)
    generalized = np.r_[0., errors / len(y)]
    augrc = float(np.sum((generalized[:-1] + generalized[1:]) / (2 * len(y))))
    return coverage, risk, float(np.mean(risk)), augrc


def quantile_threshold(score, coverage):
    # Label-free; a numerical threshold retains all ties at its boundary.
    k = math.ceil(coverage * len(score))
    return float(np.sort(score)[::-1][k - 1])


def policy(y, score, threshold):
    selected = score >= threshold
    count = int(selected.sum())
    errors = int((~y & selected).sum())
    return selected, dict(accepted=count, errors=errors, coverage=count / len(y), risk=None if count == 0 else errors / count)


def calibration(y, score):
    # Screen only: neither IC nor two-choice P(Yes) is assumed calibrated.
    clipped = np.clip(score, 1e-12, 1 - 1e-12)
    bins = np.minimum((score * 10).astype(int), 9)
    ece = 0.
    for index in range(10):
        group = bins == index
        if group.any():
            ece += group.mean() * abs(float(score[group].mean() - y[group].mean()))
    return dict(mean_score=float(score.mean()), lexical_accuracy=float(y.mean()),
                signed_gap=float((score - y).mean()), brier=float(np.mean((score - y) ** 2)),
                NLL=float(-np.mean(y * np.log(clipped) + (~y) * np.log1p(-clipped))),
                binary_event_ECE10=float(ece), NLL_clip_epsilon=1e-12)


def load(root):
    paths = {
        'Phi_test': root / 'outputs/phase33-execution-2026-10-24/heldout-analysis/per_example.csv',
        'Phi_dev': root / 'outputs/phase32-execution-2026-10-24/independent-analysis/per_example.csv',
        'Phi_arrays': root / 'outputs/phase33-execution-2026-10-24/heldout-analysis/plot_arrays.npz',
        'Qwen_test': root / 'outputs/phase4d-execution-2026-10-27/analysis/per_example.csv',
        'Qwen_dev': root / 'outputs/phase4c-execution-2026-10-26/independent-analysis/per_example.jsonl',
        'Phi_manifest': root / 'capstone/phase3/cohort_manifest_v1.json',
        'Qwen_manifest': root / 'capstone/phase4b/cohort_manifest_v1.json',
        'Phi_summary': root / 'capstone/phase33/evidence/test_summary.json',
        'Qwen_summary': root / 'capstone/phase4d/evidence/summary.json',
    }
    data = {}
    all_ids, all_question_hashes = [], []
    lam = float(np.exp(-(np.arange(37) - 36.) ** 2)[-1] / np.exp(-(np.arange(37) - 36.) ** 2).sum())
    for model, dev_n, positives, seed in [('Phi', 500, 940, 'MATH4995-G-v1-2026-10-24'), ('Qwen', 100, 742, 'MATH4995-QWEN-R0R2-v1-2026-10-26')]:
        rows = list(csv.DictReader(paths[model + '_test'].open()))
        dev = ([json.loads(line) for line in paths[model + '_dev'].read_text().splitlines()] if model == 'Qwen'
               else list(csv.DictReader(paths[model + '_dev'].open())))
        manifest = json.loads(paths[model + '_manifest'].read_text())
        ids = [r['question_id'] for r in rows]
        dev_ids = [r['question_id'] for r in dev]
        assert ids == [r['question_id'] for r in manifest['assignments'] if r['partition'] == 'sealed_test']
        assert dev_ids == [r['question_id'] for r in manifest['assignments'] if r['partition'] == 'development']
        assert len(ids) == len(set(ids)) == 2000 and len(dev_ids) == len(set(dev_ids)) == dev_n
        assert not set(ids) & set(dev_ids)
        all_ids += ids + dev_ids
        all_question_hashes += [r['question_sha256'] for r in manifest['assignments'] if r['partition'] in ['development', 'sealed_test']]
        y = np.array([int(r['primary_correct']) for r in rows], bool)
        assert int(y.sum()) == positives
        scores = {v: np.array([float(r[v + '_ic']) for r in rows]) for v in ['R0', 'R2']}
        dev_scores = {v: np.array([float(r['scientific_scores'][v]['ic'] if model == 'Qwen' else r[v + '_ic']) for r in dev]) for v in scores}
        tie = np.array([hashlib.sha256((seed + ':' + q).encode()).hexdigest() for q in ids])
        assert all(np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all() and len(np.unique(x)) == len(x) for x in list(scores.values()) + list(dev_scores.values()))
        if model == 'Phi':
            arrays = np.load(paths['Phi_arrays'], allow_pickle=False)
            assert np.array_equal(arrays['labels'], y)
            layer = np.exp(-(np.arange(33) - 32.) ** 2); layer /= layer.sum()
            token = np.exp(-(np.arange(3) - 2.) ** 2); token /= token.sum()
            f = arrays['R0_p_yes'][:, -1].astype(float) @ token
            assert np.array_equal(arrays['R0_p_yes'][:, -1], arrays['R2_p_yes'][:, -1])
            intermediate = {v: np.sum(arrays[v + '_p_yes'][:, :-1].astype(float) * layer[None, :-1, None] * token[None, None, :], axis=(1, 2)) / layer[:-1].sum() for v in scores}
        else:
            intermediate = {v: np.array([float(r[v + '_intermediate']) for r in rows]) for v in scores}
            inferred = {v: (scores[v] - (1 - lam) * intermediate[v]) / lam for v in scores}
            assert np.max(np.abs(inferred['R0'] - inferred['R2'])) < 1e-12
            # Relies on the frozen complete scientific audit; no hidden-state inference.
            f = inferred['R0']
        assert np.isfinite(f).all() and ((f >= -1e-12) & (f <= 1 + 1e-12)).all()
        for variant in scores:
            assert np.max(np.abs(scores[variant] - (lam * f + (1 - lam) * intermediate[variant]))) < 1e-12
        frozen = json.loads(paths[model + '_summary'].read_text())
        expected = ({r['variant']: r['ic_auroc'] for r in frozen['methods']} if model == 'Phi'
                    else {v: frozen['methods']['ic'][v + '_auroc'] for v in scores})
        assert all(abs(auc(y, scores[v]) - expected[v]) < 1e-12 for v in scores)
        data[model] = dict(y=y, scores=scores, dev_scores=dev_scores, tie=tie, F=f, J=intermediate,
                           supplementary={'strict_alias_em': np.array([int(r['strict_alias_correct']) for r in rows], bool),
                                          'maximum_alias_rouge': np.array([int(r['max_alias_rouge_correct']) for r in rows], bool)})
    assert len(all_ids) == len(set(all_ids)) == len(all_question_hashes) == len(set(all_question_hashes)) == 4600
    return data, paths, lam


def protected(root, paths):
    result = list(paths.values()) + [HERE / 'investigation_spec_v1.json']
    for folder in ['phase3', 'phase31', 'phase32', 'phase33', 'phase4a', 'phase4b', 'phase4c', 'phase4d']:
        result += [p for p in (root / 'capstone' / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    result += list((root / 'ql_uncertainty').glob('*.py')) + list((root / 'eval_ql_uncertainty').glob('*.py'))
    return {str(p.relative_to(root)): sha(p) for p in sorted(set(result))}


def run(args):
    cfg = json.loads((HERE / 'investigation_spec_v1.json').read_text())
    data, paths, lam = load(ROOT)
    before = protected(ROOT, paths)
    args.out.mkdir(parents=True, exist_ok=True)
    aggregate, policy_rows, fixed, grid_rows, calibration_rows, sensitivity, reanchored = [], [], [], [], [], [], []
    private, shifts = {}, {}
    for model, block in data.items():
        y, scores, tie = block['y'], block['scores'], block['tie']
        shift = scores['R2'] - scores['R0']
        shifts[model] = dict(positive=int((shift > 0).sum()), zero=int((shift == 0).sum()),
            negative=int((shift < 0).sum()), minimum=float(shift.min()), maximum=float(shift.max()),
            mean=float(shift.mean()), population_SD=float(shift.std()))
        for variant, score in scores.items():
            c, r, area, generalized = risk_curve(y, score, tie)
            error_rate = float((~y).mean())
            redundant = .5 * error_rate ** 2 + error_rate * (1 - error_rate) * (1 - auc(y, score))
            assert abs(generalized - redundant) < 1e-12
            aggregate.append(dict(model=model, variant=variant, n=len(y), accuracy=float(y.mean()), auroc=auc(y, score), AURC_right_step=area, AUGRC_trapezoid=generalized, AUGRC_identity_error=abs(generalized - redundant)))
            calibration_rows.append(dict(model=model, variant=variant, **calibration(y, score)))
            private[model + '_' + variant + '_risk'] = r
            for coverage in cfg['ranking']['fixed_coverage_points']:
                k = math.ceil(coverage * len(y))
                fixed.append(dict(model=model, variant=variant, coverage=k / len(y), accepted=k, errors=int(round(r[k - 1] * k)), risk=float(r[k - 1])))
            for target in cfg['thresholds']['coverage_targets']:
                tau = quantile_threshold(block['dev_scores'][variant], target)
                baseline, base_policy = policy(y, score, tau)
                for evaluated in scores:
                    accepted, result = policy(y, scores[evaluated], tau)
                    overlap = int((accepted & baseline).sum()); union = int((accepted | baseline).sum())
                    policy_rows.append(dict(model=model, development_n=len(block['dev_scores'][variant]), target_coverage=target, threshold_source=variant, evaluated_score=evaluated, threshold=tau,
                        development_coverage=float((block['dev_scores'][variant] >= tau).mean()), **result,
                        coverage_change_vs_same_threshold_source_score=result['coverage'] - base_policy['coverage'],
                        changed_decisions=int((accepted != baseline).sum()), added=int((accepted & ~baseline).sum()), removed=int((baseline & ~accepted).sum()), Jaccard=None if not union else overlap / union))
                    if target == .25:
                        for label_name, label in block['supplementary'].items():
                            _, alternate = policy(label, scores[evaluated], tau)
                            sensitivity.append(dict(model=model, target=label_name, threshold_source=variant, evaluated_score=evaluated, **alternate))
        for target in cfg['thresholds']['coverage_targets']:
            accepted = {v: policy(y, scores[v], quantile_threshold(block['dev_scores'][v], target))[0] for v in scores}
            overlap = int((accepted['R0'] & accepted['R2']).sum())
            union = int((accepted['R0'] | accepted['R2']).sum())
            reanchored.append(dict(model=model, target_coverage=target,
                R0_accepted=int(accepted['R0'].sum()), R2_accepted=int(accepted['R2'].sum()),
                overlap=overlap, changed_decisions=int((accepted['R0'] != accepted['R2']).sum()),
                Jaccard=None if not union else overlap / union))
        i, j = np.triu_indices(len(y), 1)
        for mass in cfg['lambda']['grid']:
            x = {v: mass * block['F'] + (1 - mass) * block['J'][v] for v in scores}
            delta = x['R2'] - x['R0']
            assert np.max(np.abs(delta - (1 - mass) * (block['J']['R2'] - block['J']['R0']))) < 1e-12
            if mass == 1:
                assert np.array_equal(x['R0'], x['R2'])
            selected = {v: set(ordering(x[v], tie)[:500]) for v in scores}
            gap = x['R0'][i] - x['R0'][j]
            perturbation = delta[i] - delta[j]
            flipped = gap * (gap + perturbation) < 0
            # Necessary margin condition, not a guarantee of stability or monotonicity.
            vulnerable = np.abs(gap) < np.abs(perturbation)
            assert not (flipped & ~vulnerable).any()
            grid_rows.append(dict(model=model, final_mass=mass, original_mass=abs(mass - lam) < 1e-15,
                R0_auroc=auc(y, x['R0']), R2_auroc=auc(y, x['R2']), AUROC_R2_minus_R0=auc(y, x['R2']) - auc(y, x['R0']),
                spearman=float(np.corrcoef(ranks(x['R0']), ranks(x['R2']))[0, 1]), churn25=1 - len(selected['R0'] & selected['R2']) / 500,
                R0_accepted_errors=int((~y[list(selected['R0'])]).sum()), R2_accepted_errors=int((~y[list(selected['R2'])]).sum()),
                mean_abs_score_difference=float(np.abs(delta).mean()), strict_pair_reversals=int(flipped.sum()), vulnerable_pairs=int(vulnerable.sum()), total_pairs=len(i)))
        private[model + '_F'] = block['F']
        private[model + '_J0'] = block['J']['R0']
        private[model + '_J2'] = block['J']['R2']
    assert before == protected(ROOT, paths)
    for name, rows in [('ranking', aggregate), ('threshold_transfer', policy_rows), ('reanchored_selection', reanchored), ('fixed_coverage', fixed), ('lambda', grid_rows), ('calibration_screen', calibration_rows), ('evaluator_sensitivity', sensitivity)]:
        table(args.out / (name + '.csv'), rows)
    np.savez_compressed(args.out / 'private_plot_arrays.npz', **private)
    result = dict(status=STATUS, analysis_spec_sha256=sha(HERE / 'investigation_spec_v1.json'), code_sha256=sha(Path(__file__)),
        unchanged_frozen_input_hashes=before, protected_files_unchanged=True, pretrained_inference=False,
        no_threshold_label_fitting=True, no_parameter_optimization=True, new_confirmatory_claim=False,
        validation=dict(distinct_development_evaluation_queries=4600, exact_manifest_order=True, original_AUROCs_and_score_reconstruction=True, shared_final_reconstruction=True, AUGRC_AUROC_identity=True, lambda_factorization_and_margin_condition=True),
        final_mass_original=lam, ranking=aggregate, threshold_transfer=policy_rows, fixed_coverage=fixed,
        lambda_grid=grid_rows, calibration_screen=calibration_rows, supplementary_evaluator_sensitivity=sensitivity,
        reanchored_selection=reanchored, observed_pointwise_score_shifts=shifts)
    dump(args.out / 'summary.json', result)
    print(json.dumps(dict(status=STATUS, ranking=aggregate, threshold25=[r for r in policy_rows if r['target_coverage'] == .25], protected_files=len(before)), indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
