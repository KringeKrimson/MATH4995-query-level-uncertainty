"""Independent scalar checks and nontrivial synthetic counterexamples; CPU only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from capstone.phase5 import analyze as a


def main(base):
    labels = np.array([1, 0, 1, 0], bool)
    score = np.array([.9, .8, .7, .6])
    tie = np.array(['a', 'b', 'c', 'd'])
    _, risk, aurc, augrc = a.risk_curve(labels, score, tie)
    assert np.allclose(risk, [0, .5, 1/3, .5])
    assert abs(aurc - 1/3) < 1e-15 and abs(augrc - .1875) < 1e-15
    assert a.auc(labels, score) == .75
    # Monotone scale changes preserve rank metrics but can change a fixed policy.
    raw = np.array([.1, .3, .5, .7]); shifted = .2 + .8 * raw
    assert a.auc(labels, raw) == a.auc(labels, shifted)
    assert a.risk_curve(labels, raw, tie)[2] == a.risk_curve(labels, shifted, tie)[2]
    assert a.policy(labels, raw, .4)[1]['accepted'] == 2
    assert a.policy(labels, shifted, .4)[1]['accepted'] == 3
    assert a.policy(labels, shifted, a.quantile_threshold(shifted, .5))[1]['accepted'] == 2
    assert a.policy(labels, score, 1.)[1]['risk'] is None
    assert a.policy(labels, np.ones(4), a.quantile_threshold(np.ones(4), .25))[1]['coverage'] == 1
    # Pairwise disagreement can increase then decrease as final mass increases.
    f = np.array([.6, .4]); j0 = np.array([.4, .6]); j2 = np.array([.1, .9])
    reversal = lambda mass: np.sign(np.diff(mass*f + (1-mass)*j0))[0] != np.sign(np.diff(mass*f + (1-mass)*j2))[0]
    assert not reversal(0) and reversal(.6) and not reversal(.9)
    # Arbitrarily small score perturbations do not ensure small AUROC perturbations.
    f = np.full(2, .5); j0 = np.array([.9, .1]); j2 = j0[::-1]; mass = .9999
    s0, s2 = mass*f + (1-mass)*j0, mass*f + (1-mass)*j2
    assert np.max(abs(s2-s0)) < .0001 and a.auc(np.array([1,0],bool), s0) - a.auc(np.array([1,0],bool), s2) == 1
    # Top-label ECE can conceal event-calibration residuals after folding s and1-s.
    scores = np.array([.2]*10 + [.8]*10); y = np.array([1]*4 + [0]*6 + [1]*10, bool)
    assert abs(a.calibration(y, scores)['binary_event_ECE10'] - .2) < 1e-12
    confidence = np.maximum(scores, 1-scores); predicted_correct = (scores >= .5) == y
    assert abs(float(confidence.mean() - predicted_correct.mean())) < 1e-12
    # Fresh scalar implementation on actual pre-existing lower-dimensional captures.
    data, paths, lam = a.load(ROOT)
    summary = json.loads((base/'summary.json').read_text())
    max_auc = max_area = max_policy = max_lambda = max_grid_auc = 0.
    for model, block in data.items():
        y = block['y'].tolist(); n = len(y)
        difference = block['scores']['R2'] - block['scores']['R0']
        observed = summary['observed_pointwise_score_shifts'][model]
        assert observed['positive'] == sum(float(x)>0 for x in difference)
        for variant, array in block['scores'].items():
            values = array.tolist()
            indices = sorted(range(n), key=lambda i: (-values[i], block['tie'][i]))
            pos = [values[i] for i in range(n) if y[i]]; neg = [values[i] for i in range(n) if not y[i]]
            auc = math.fsum(1 if x>z else .5 if x==z else 0 for x in pos for z in neg)/(len(pos)*len(neg))
            saved = next(r for r in summary['ranking'] if r['model']==model and r['variant']==variant)
            max_auc = max(max_auc, abs(auc-saved['auroc']))
            # Harmonic contribution of each error is independent of cumulative-curve code.
            harmonic = [0.] * (n+1)
            for k in range(n,0,-1): harmonic[k-1] = harmonic[k] + 1/k
            area = math.fsum(harmonic[r] for r, i in enumerate(indices) if not y[i])/n
            max_area = max(max_area, abs(area-saved['AURC_right_step']))
        for r in [r for r in summary['threshold_transfer'] if r['model']==model]:
            dev = sorted(block['dev_scores'][r['threshold_source']].tolist(), reverse=True)
            tau = dev[math.ceil(len(dev)*r['target_coverage'])-1]
            accepted = [i for i,x in enumerate(block['scores'][r['evaluated_score']]) if x >= tau]
            errors = sum(not y[i] for i in accepted)
            assert r['threshold']==tau and r['accepted']==len(accepted) and r['errors']==errors
            max_policy = max(max_policy, abs(r['risk'] - errors/len(accepted)))
            if observed['negative']==0:
                if r['threshold_source']=='R0' and r['evaluated_score']=='R2': assert r['removed']==0
                if r['threshold_source']=='R2' and r['evaluated_score']=='R0': assert r['added']==0
        for r in [r for r in summary['reanchored_selection'] if r['model']==model]:
            masks = {}
            for variant in ['R0','R2']:
                dev = sorted(block['dev_scores'][variant].tolist(), reverse=True)
                threshold = dev[math.ceil(len(dev)*r['target_coverage'])-1]
                masks[variant] = {i for i,x in enumerate(block['scores'][variant]) if x>=threshold}
            assert r['overlap']==len(masks['R0'] & masks['R2'])
            assert r['changed_decisions']==len(masks['R0'] ^ masks['R2'])
        for r in [r for r in summary['lambda_grid'] if r['model']==model]:
            mass = r['final_mass']
            selected = {}
            for variant in ['R0','R2']:
                direct = [math.fsum([mass*float(f), (1-mass)*float(j)]) for f,j in zip(block['F'],block['J'][variant])]
                vector = mass*block['F'] + (1-mass)*block['J'][variant]
                max_lambda = max(max_lambda, max(abs(x-z) for x,z in zip(direct,vector)))
                values = np.asarray(direct)
                positive = values[block['y']];negative = values[~block['y']]
                pairs = float(((positive[:,None]>negative[None,:]) + .5*(positive[:,None]==negative[None,:])).mean())
                max_grid_auc = max(max_grid_auc, abs(pairs-r[variant+'_auroc']))
                selected[variant] = set(sorted(range(n),key=lambda i:(-direct[i],block['tie'][i]))[:500])
                assert r[variant+'_accepted_errors']==sum(not y[i] for i in selected[variant])
            assert abs(r['churn25']-(1-len(selected['R0'] & selected['R2'])/500))<1e-12
            if r['original_mass']:
                expected_churn = .132 if model=='Phi' else .028
                assert abs(r['churn25'] - expected_churn) < 1e-12
    assert max(max_auc, max_area, max_policy, max_lambda, max_grid_auc) < 1e-12
    assert all(a.sha(ROOT/path)==digest for path,digest in summary['unchanged_frozen_input_hashes'].items())
    result=dict(status='INDEPENDENT_CPU_VALIDATION_PASS',inferential_status=a.STATUS,
        synthetic_fixtures=['hand-computed_AURC_AUGRC_AUROC','monotone_rank_invariance_fixed_threshold_failure','empty_acceptance_undefined_risk','ties_retained','nonmonotone_lambda_ranking','arbitrarily_small_scores_large_AUC_change','top_label_ECE_event_ECE_distinction'],
        actual_records=4600,max_pairwise_AUROC_error=max_auc,max_harmonic_AURC_error=max_area,max_policy_error=max_policy,max_scalar_mixture_error=max_lambda,
        all48_lambda_AUROCs_and_selections_replayed=True,max_lambda_pairwise_AUROC_error=max_grid_auc,
        independent_validator_sha256=a.sha(Path(__file__)),
        all_prior_input_hashes_unchanged=True,new_pretrained_inference=False,new_confirmatory_claim=False)
    a.dump(base/'independent_validation.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True)
    main(p.parse_args().analysis)
