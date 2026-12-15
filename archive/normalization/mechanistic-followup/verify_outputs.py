"""Separate CPU verification of Phase 4A scalar decompositions, metrics and files."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ql_uncertainty.internal_confidence import compute_positional_attention
from capstone.phase32.analyze_development import auc_pairs, rank_changes


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis', type=Path, required=True)
    ap.add_argument('--original', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    s = json.loads((a.analysis/'summary.json').read_text())
    src = np.load(a.original/'plot_arrays.npz', allow_pickle=False)
    arrays = np.load(a.analysis/'private_plot_arrays.npz', allow_pickle=False)
    rows = list(csv.DictReader((a.analysis/'comparison.csv').open()))
    errors = []; y = src['labels']
    old = list(csv.DictReader((a.original/'per_example.csv').open()))
    tie = [hashlib.sha256(('MATH4995-G-v1-2026-10-24:'+r['question_id']).encode()).hexdigest() for r in old]
    for w in s['weights']:
        name, alpha = w['aggregation'], w['alpha']
        lw = ([1/33]*33 if alpha is None else compute_positional_attention(33, 32, w=alpha))
        tw = ([1/3]*3 if alpha is None else compute_positional_attention(3, 2, w=alpha))
        assert np.allclose(lw, w['layer_weights'], atol=1e-16, rtol=1e-14)
        assert np.allclose(tw, w['token_weights'], atol=1e-16, rtol=1e-14)
        for v in ['R0','R2']:
            p = src[v+'_p_yes']
            f = np.array([math.fsum(float(p[q,32,j])*float(lw[32])*float(tw[j]) for j in range(3)) for q in range(2000)])
            inter = np.array([math.fsum(float(p[q,l,j])*float(lw[l])*float(tw[j]) for l in range(32) for j in range(3)) for q in range(2000)])
            ic = f+inter
            for key, actual in [('shared_final', f), (v+'_ic', ic), (v+'_intermediate', inter/(1-lw[-1]))]:
                error = float(np.max(np.abs(actual-arrays[name+'_'+key]))); errors.append(error); assert error < 1e-12
            for kind, score in [('aggregate', ic), ('intermediate_only', inter/(1-lw[-1]))]:
                row = next(r for r in rows if r['aggregation']==name and r['score']==kind)
                assert abs(auc_pairs(y,score)-float(row[v+'_auroc'])) < 1e-12
        for kind, suffix in [('aggregate','ic'),('intermediate_only','intermediate')]:
            a0, a2 = arrays[name+'_R0_'+suffix], arrays[name+'_R2_'+suffix]
            row = next(r for r in rows if r['aggregation']==name and r['score']==kind)
            changes = rank_changes(a0,a2)
            assert abs(changes['spearman']-float(row['spearman_R0_R2'])) < 1e-12
            assert changes['strict_order_reversals'] == int(row['strict_pair_reversals'])
            order0 = sorted(range(2000), key=lambda i:(-a0[i],tie[i]))[:500]
            order2 = sorted(range(2000), key=lambda i:(-a2[i],tie[i]))[:500]
            assert len(set(order0)&set(order2)) == int(row['accepted_overlap'])
    for path, expected in s['unchanged_frozen_inputs_sha256'].items(): assert sha(ROOT/path)==expected
    evidence = {'status': 'SEPARATE_CPU_VERIFICATION_PASS', 'date_hong_kong': '2026-10-26',
                'max_independent_scalar_error': max(errors), 'author_weight_function_parity': True,
                'independent_pairwise_AUROC_and_rank_metrics': True, 'label_free_tie_selection_parity': True,
                'frozen_files_rehashed_unchanged': len(s['unchanged_frozen_inputs_sha256']),
                'pretrained_inference': False,
                'source_sha256': {str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/'capstone/phase4a/mechanisms.py',ROOT/'capstone/phase4a/audit_qwen_cpu.py',ROOT/'capstone/phase4a/plot_mechanisms.py')},
                'figures': {p.name:sha(p) for p in sorted((ROOT/'capstone/phase4a/figures').glob('*')) if p.is_file()}}
    a.out.write_text(json.dumps(evidence, indent=2)+'\n'); print(json.dumps(evidence, indent=2))


if __name__ == '__main__': main()
