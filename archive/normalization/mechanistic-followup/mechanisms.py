"""Post-hoc exploratory CPU analysis of immutable Phase 3.3 probability caches.

No model loading, inference, new labels, fitting, or changes to frozen analysis.
Alpha multiplies squared distance on BOTH axes, as in released IC code.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = 'MATH4995-G-v1-2026-10-24'
STATUS = 'POST_HOC_EXPLORATORY_ON_UNSEALED_PHI_TEST2000'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + '\n')


def write_csv(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def ranks(x):
    order = np.argsort(x, kind='stable')
    z = np.asarray(x)[order]
    starts = np.r_[0, np.flatnonzero(z[1:] != z[:-1]) + 1]
    ends = np.r_[starts[1:], len(z)]
    r = np.empty(len(z), float)
    r[order] = np.repeat((starts + ends + 1) / 2, ends - starts)
    return r


def auc(y, s):
    p, n = int(y.sum()), int((~y).sum())
    v = float((ranks(s)[y].sum() - p*(p+1)/2)/(p*n))
    # Independent positive-negative comparison, half credit for exact ties.
    a, b = s[y, None], s[~y][None, :]
    check = float(((a > b) + .5*(a == b)).mean())
    assert abs(v-check) < 1e-12
    return v


def comparison(a, b, tie):
    i, j = np.triu_indices(len(a), 1)
    da, db = np.sign(a[i]-a[j]), np.sign(b[i]-b[j])
    ra, rb = ranks(a), ranks(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    k = len(a)//4
    aa = set(np.lexsort((tie, -a))[:k])
    bb = set(np.lexsort((tie, -b))[:k])
    return {'spearman_R0_R2': rho, 'strict_pair_reversals': int((da*db < 0).sum()),
            'ties_created': int(((da != 0) & (db == 0)).sum()),
            'ties_broken': int(((da == 0) & (db != 0)).sum()),
            'aggregate_tied_pairs_R0': int((da == 0).sum()),
            'aggregate_tied_pairs_R2': int((db == 0).sum()),
            'accepted_k': k, 'accepted_overlap': len(aa & bb),
            'accepted_churn': 1-len(aa & bb)/k}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis', type=Path, default=ROOT/'outputs/phase33-execution-2026-10-24/heldout-analysis')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    protected = [p for p in (ROOT/'capstone/phase33').rglob('*') if p.is_file()]
    protected += [a.analysis/k for k in ['plot_arrays.npz', 'per_example.csv', 'test_summary.json']]
    protected += [ROOT/'capstone/extension_g/readouts.py', ROOT/'capstone/phase3/protocol_v1.json']
    before = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    d = np.load(a.analysis/'plot_arrays.npz', allow_pickle=False)
    y = d['labels']
    pr = {v: d[v+'_p_yes'].astype(np.float64) for v in ['R0', 'R2']}
    assert y.shape == (2000,) and y.dtype == bool and int(y.sum()) == 940
    for v, p in pr.items():
        assert p.shape == (2000, 33, 3) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        assert np.array_equal(p[:, -1], pr['R0'][:, -1])
    records = list(csv.DictReader((a.analysis/'per_example.csv').open()))
    ids = [r['question_id'] for r in records]
    manifest = json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text())
    # CSV and NPZ were emitted together by the independently validated Phase 3.3 audit.
    assert len(set(ids)) == 2000 and [bool(int(r['primary_correct'])) for r in records] == y.tolist()
    assert ids == [e['question_id'] for e in manifest['assignments'] if e['partition'] == 'sealed_test']
    tie = np.array([hashlib.sha256((SEED+':'+q).encode()).hexdigest() for q in ids])
    rows, weights, detail = [], [], {}
    max_reconstruction = max_scalar = max_factorization = 0.
    for name, alpha in [('alpha0.5', .5), ('alpha1', 1.), ('alpha2', 2.), ('naive', None)]:
        l = np.ones(33) if alpha is None else np.exp(-alpha*(np.arange(33)-32.)**2)
        t = np.ones(3) if alpha is None else np.exp(-alpha*(np.arange(3)-2.)**2)
        l /= l.sum(); t /= t.sum()
        assert abs(l.sum()-1) < 1e-15 and abs(t.sum()-1) < 1e-15
        lam = float(l[-1]); scale = float(l[:-1].sum())
        f = lam*(pr['R0'][:, -1] @ t)
        weights.append({'aggregation': name, 'alpha': alpha, 'final_mass': lam,
                        'intermediate_mass': scale, 'top_right_mass': lam*t[-1],
                        'layer_weights': l.tolist(), 'token_weights': t.tolist()})
        ic, inter = {}, {}
        for v, p in pr.items():
            ic[v] = np.sum(p*l[None, :, None]*t[None, None, :], axis=(1, 2))
            inter[v] = np.sum(p[:, :-1]*l[None, :-1, None]*t[None, None, :], axis=(1, 2))/scale
            err = float(np.max(np.abs(ic[v] - (f+scale*inter[v]))))
            max_reconstruction = max(max_reconstruction, err)
            assert err < 1e-14
            # Full scalar math.fsum replay on every query, independent reduction path.
            scalar = np.array([math.fsum(float(p[q, z, j])*float(l[z])*float(t[j]) for z in range(33) for j in range(3)) for q in range(2000)])
            err = float(np.max(np.abs(scalar-ic[v])))
            max_scalar = max(max_scalar, err); assert err < 1e-14
            if name == 'alpha1':
                assert np.max(np.abs(ic[v]-d[v+'_ic'])) < 1e-12
                assert np.max(np.abs(ic[v]-np.array([float(r[v+'_ic']) for r in records]))) < 1e-12
            if name == 'naive':
                assert np.max(np.abs(ic[v]-p.mean((1, 2)))) < 1e-14
                assert np.max(np.abs(ic[v]-np.array([float(r[v+'_naive_average']) for r in records]))) < 1e-12
        delta = ic['R2']-ic['R0']; dj = inter['R2']-inter['R0']
        fe = float(np.max(np.abs(delta-scale*dj))); max_factorization = max(max_factorization, fe)
        assert fe < 1e-14 and np.max(np.abs(delta)) <= scale+1e-14
        local_bound = np.sum(np.abs(pr['R2'][:, :-1]-pr['R0'][:, :-1])*l[None, :-1, None]*t[None, None, :], axis=(1, 2))
        assert np.all(np.abs(delta) <= local_bound+1e-14)
        detail[name] = {'shared_final': f, **{v+'_ic': ic[v] for v in ic}, **{v+'_intermediate': inter[v] for v in inter}}
        for kind, scores in [('aggregate', ic), ('intermediate_only', inter)]:
            change = scores['R2']-scores['R0']
            row = {'status': STATUS, 'aggregation': name, 'score': kind,
                   'final_mass': lam, 'intermediate_mass': scale,
                   'R0_auroc': auc(y, scores['R0']), 'R2_auroc': auc(y, scores['R2']),
                   'delta_mean': float(change.mean()), 'delta_mean_abs': float(np.abs(change).mean()),
                   'delta_rms': float(np.sqrt(np.mean(change**2))), 'delta_max_abs': float(np.abs(change).max()),
                   **comparison(scores['R0'], scores['R2'], tie)}
            row['auroc_difference'] = row['R2_auroc']-row['R0_auroc']
            for v in scores:
                accepted = np.lexsort((tie, -scores[v]))[:500]
                row[v+'_accepted_errors'] = int((~y[accepted]).sum())
                # Changing aggregation does NOT change cached sigmoid endpoints.
                p = pr[v] if kind == 'aggregate' else pr[v][:, :-1]
                lw = l if kind == 'aggregate' else l[:-1]/scale
                row[v+'_exact_endpoint_cells'] = int(((p == 0) | (p == 1)).sum())
                row[v+'_mean_weight_mass_on_endpoints'] = float(np.mean(np.sum(((p == 0) | (p == 1))*lw[None, :, None]*t[None, None, :], axis=(1, 2))))
            rows.append(row)
    frozen = json.loads((a.analysis/'test_summary.json').read_text())
    baseline = next(r for r in rows if r['aggregation'] == 'alpha1' and r['score'] == 'aggregate')
    assert abs(baseline['auroc_difference']-frozen['primary_R2_minus_R0']['estimate']) < 1e-12
    assert abs(baseline['accepted_churn']-.132) < 1e-12
    # A counterexample: exact deterministic score attenuation need NOT preserve ranks/AUC.
    # Shared F is query-dependent. R2 intermediate score changes can reverse aggregate pairs.
    fa = np.array([.1, .11]); j0 = np.array([.1, .2]); j2 = np.array([.9, .1])
    assert np.sign((fa+.2*j0)[0]-(fa+.2*j0)[1]) != np.sign((fa+.2*j2)[0]-(fa+.2*j2)[1])
    after = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    assert before == after
    report = {'status': STATUS, 'n': len(y), 'positive': int(y.sum()), 'alphas_fixed_not_selected': [.5, 1, 2],
              'naive': 'uniform 33 x 3', 'axes': 'same alpha on layer AND token squared distance',
              'unchanged_frozen_inputs_sha256': before, 'code_sha256': sha(Path(__file__)),
              'all_protected_files_unchanged': True, 'new_gpu_inference': False,
              'validation': {'max_decomposition_error': max_reconstruction,
                             'max_scalar_fsum_error': max_scalar,
                             'max_delta_factorization_error': max_factorization,
                             'alpha1_and_naive_original_score_parity': True,
                             'all_rank_auroc_matches_pairwise': True,
                             'final_row_bitwise_equal': True,
                             'counterexample_rejects_universal_rank_invariance': True},
              'weights': weights, 'metrics': rows,
              'interpretation': 'Post-hoc exploratory; no new confirmatory effect, CI, tuning, alpha winner, or change to Phase 3.3.'}
    dump(a.out/'summary.json', report); write_csv(a.out/'comparison.csv', rows)
    np.savez_compressed(a.out/'private_plot_arrays.npz', **{name+'_'+key: v for name, block in detail.items() for key, v in block.items()})
    print(json.dumps({'status': STATUS, 'validation': report['validation'], 'frozen_files_verified': len(before)}))


if __name__ == '__main__':
    main()
