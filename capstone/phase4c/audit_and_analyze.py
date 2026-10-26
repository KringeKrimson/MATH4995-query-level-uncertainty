"""CPU-only independent Qwen development audit; never loads pretrained weights/test data."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors.torch import load_file
from capstone.phase4b import workflow as w, statistics as st
from capstone.extension_g import checkpoints as cp
from capstone.phase32.verify_analysis import pair_auc, pair_bootstrap


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def rank_correlation(x, y):
    a, b = st.ranks(x), st.ranks(y)
    return None if np.std(a) == 0 or np.std(b) == 0 else float(np.corrcoef(a, b)[0, 1])


def analyze(capture, data, out, saved_analysis):
    if out.resolve().is_relative_to(capture.resolve()):
        raise ValueError('Write analysis outside immutable capture')
    torch.set_num_threads(1)
    audit = w.audit(capture, data, 'development')
    _, lock, rows = w.rows_for(data, 'development')
    assert len(rows) == 100 and len({r['question_id'] for r in rows}) == 100
    context = load_file(str(capture/'provenance/context.safetensors'))
    head = context['head'].numpy().astype(np.float64)
    gamma = context['gamma'].numpy().astype(np.float64)
    layers = np.exp(-np.square(np.arange(37, dtype=float)-36)); layers /= layers.sum()
    tokens = np.exp(-np.square(np.arange(6, dtype=float)-5)); tokens /= tokens.sum()
    joint = layers[:, None]*tokens
    assert abs(math.fsum(joint.ravel())-1) < 1e-12
    records, tensors = zip(*(cp.load_record(capture, r['question_id']) for r in rows))
    y = np.array([r['correct'] for r in records], bool)
    maxima = dict(margin_fp64_absolute_error=0., margin_tolerance_fraction=0.,
                  sigmoid_absolute_error=0., scalar_absolute_error=0.,
                  decomposition_absolute_error=0., native_saved_softmax_error=0.)
    probability, margins = {}, {}
    for variant in ['R0', 'R2']:
        probability[variant] = np.stack([t[variant+'_p_yes'].numpy() for t in tensors])
        margins[variant] = np.stack([t[variant+'_margins'].numpy() for t in tensors])
    for r, t in zip(records, tensors):
        h = t['hidden_selected'].numpy().astype(np.float64)[:, 0]
        assert h.shape == (37, 6, 2048) and np.isfinite(h).all()
        for variant in ['R0', 'R2']:
            x = h.copy()
            if variant == 'R2':
                x[:-1] = h[:-1]/np.sqrt(np.mean(h[:-1]**2, axis=-1, keepdims=True)+1e-6)*gamma
            reference = x @ head.T
            reference_margin = reference[..., 0]-reference[..., 1]
            margin = t[variant+'_margins'].numpy().astype(float)
            p = t[variant+'_p_yes'].numpy().astype(float)
            tolerance = 2e-4+2e-5*np.abs(reference_margin)
            difference = np.abs(margin-reference_margin)
            assert np.all(difference <= tolerance)
            maxima['margin_fp64_absolute_error'] = max(maxima['margin_fp64_absolute_error'], float(difference.max()))
            maxima['margin_tolerance_fraction'] = max(maxima['margin_tolerance_fraction'], float((difference/tolerance).max()))
            error = float(np.max(np.abs(p-sigmoid(margin))))
            assert error <= 2e-7 and np.all((p >= 0) & (p <= 1))
            maxima['sigmoid_absolute_error'] = max(maxima['sigmoid_absolute_error'], error)
            independent_ic = math.fsum(float(p[i, j])*float(joint[i, j]) for i in range(37) for j in range(6))
            error = abs(independent_ic-r['scientific_scores'][variant]['ic'])
            assert error <= 1e-12
            maxima['scalar_absolute_error'] = max(maxima['scalar_absolute_error'], error)
        for key in ['logits', 'margins', 'p_yes']:
            assert torch.equal(t['R0_'+key][-1], t['R2_'+key][-1])
        delta = r['scientific_scores']['R2']['ic']-r['scientific_scores']['R0']['ic']
        dj = r['scientific_scores']['R2']['intermediate_only']-r['scientific_scores']['R0']['intermediate_only']
        error = abs(delta-layers[:-1].sum()*dj)
        assert error < 1e-12
        maxima['decomposition_absolute_error'] = max(maxima['decomposition_absolute_error'], error)
        nz = t['native_logits_fp16'].numpy().astype(float)
        error = float(np.max(np.abs(sigmoid(nz[..., 0]-nz[..., 1])-t['native_p_yes_fp16'].numpy())))
        assert error <= .001
        maxima['native_saved_softmax_error'] = max(maxima['native_saved_softmax_error'], error)
    summary = st.summary(records, 'development')
    for score in ['ic', 'intermediate_only', 'naive_average', 'top_right']:
        for v in ['R0', 'R2']:
            assert abs(pair_auc(y, [r['scientific_scores'][v][score] for r in records])-summary['methods'][score][v+'_auroc']) < 1e-12
    ci = pair_bootstrap(y, [r['scientific_scores']['R0']['ic'] for r in records], [r['scientific_scores']['R2']['ic'] for r in records])
    assert np.allclose(ci, summary['primary_R2_minus_R0']['interval95'], atol=1e-12, rtol=0)
    saved = json.loads((saved_analysis/'summary.json').read_text())
    for key, value in summary.items():
        assert saved[key] == value, ('Saved analysis mismatch', key)
    native = {score:pair_auc(y, [r['native_scores'][score] for r in records]) for score in ['ic', 'intermediate_only', 'naive_average', 'top_right']}
    native_p = np.stack([t['native_p_yes_fp16'].numpy().astype(float) for t in tensors])
    native_z = np.stack([t['native_logits_fp16'].numpy().astype(float) for t in tensors])
    cells = []
    for i in range(37):
        for j in range(6):
            row = dict(entry=i, relative_position=j-6, layer_weight=float(layers[i]), token_weight=float(tokens[j]),
                       probability_spearman=rank_correlation(probability['R0'][:,i,j], probability['R2'][:,i,j]),
                       margin_spearman=rank_correlation(margins['R0'][:,i,j], margins['R2'][:,i,j]))
            for v in ['R0', 'R2']:
                p, m = probability[v][:,i,j], margins[v][:,i,j]
                row.update({v+'_probability_auroc':pair_auc(y,p), v+'_margin_auroc':pair_auc(y,m),
                            v+'_probability_unique':len(np.unique(p)), v+'_margin_unique':len(np.unique(m)),
                            v+'_saturated_zero':int((p==0).sum()), v+'_saturated_one':int((p==1).sum()),
                            v+'_mean_probability':float(p.mean(dtype=float))})
            cells.append(row)
    saved_cells=list(csv.DictReader((saved_analysis/'cell_diagnostics.csv').open()))
    assert len(saved_cells)==444
    for saved_cell in saved_cells:
        v=saved_cell['variant'];i=int(saved_cell['returned_entry']);j=int(saved_cell['relative_token'])+6
        computed=cells[i*6+j]
        for original,key in [('probability_auroc','probability_auroc'),('margin_auroc','margin_auroc'),
                             ('probability_unique','probability_unique'),('margin_unique','margin_unique'),
                             ('saturated_zero','saturated_zero'),('saturated_one','saturated_one'),
                             ('mean_probability','mean_probability')]:
            assert abs(float(saved_cell[original])-computed[v+'_'+key]) < 1e-12
    out.mkdir(parents=True, exist_ok=True)
    with (out/'cell_comparison.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,list(cells[0]),lineterminator='\n');writer.writeheader();writer.writerows(cells)
    lengths = np.array([r['generated_tokens'] for r in records])
    sessions=json.loads((capture/'manifest.json').read_text())['sessions']
    runtime=dict(model_allocations=sum(s['model_allocations'] for s in sessions), sessions=len(sessions),
                 model_loading_seconds=sum(s['loading_seconds'] for s in sessions),
                 generation_seconds=sum(r['generation_seconds'] for r in records),
                 assessment_seconds=sum(r['assessment_seconds'] for r in records),
                 scientific_CPU_seconds=sum(r['scientific_CPU_seconds'] for r in records),
                 complete_query_compute_seconds=sum(r['query_seconds'] for r in records),
                 generation_tokens_including_stop=int(lengths.sum()),
                 max_allocated_gib=max([s['loading_peak_allocated_bytes'] for s in sessions]+[r['peak_cuda_allocated_bytes'] for r in records])/2**30,
                 max_reserved_gib=max([s['loading_peak_reserved_bytes'] for s in sessions]+[r['peak_cuda_reserved_bytes'] for r in records])/2**30)
    runtime['generation_tokens_per_second_including_stop']=int(lengths.sum())/runtime['generation_seconds']
    # Native log timestamps bound persistence/loop overhead; this is not isolated disk I/O.
    native_log=saved_analysis.parent/'math4995-qwen-development100-v1.log'
    if native_log.exists():
        events=json.loads(native_log.read_text())
        commits={int(e['data'].split('Committed Qwen chunk ')[1].split()[0]):e['time'] for e in events if 'Committed Qwen chunk ' in e.get('data','')}
        assert set(commits)=={1,2,3,4} and all(commits[i]<commits[i+1] for i in [1,2,3])
        runtime['native_chunk_commit_seconds']=commits
        runtime['q26_to_q100_persistence_loop_residual_seconds']=commits[4]-commits[1]-sum(r['query_seconds'] for r in records[25:])
        runtime['residual_definition']='Native chunk4 minus chunk1 timestamp, less measured query26..100 compute; includes durable records, chunk compression, gates and log scheduling; not isolated disk I/O.'
    delta_j=np.array([r['scientific_scores']['R2']['intermediate_only']-r['scientific_scores']['R0']['intermediate_only'] for r in records])
    delta_ic=np.array([r['scientific_scores']['R2']['ic']-r['scientific_scores']['R0']['ic'] for r in records])
    native_ic_delta=np.array([r['native_scores']['ic']-r['scientific_scores']['R0']['ic'] for r in records])
    summary.update(independent_audit=audit, independent_numpy_float64=maxima, saved_analysis_exact_replay=True,
                   independent_444_cell_table_replay=True,
                   negative=int((~y).sum()), native_fp16_auroc=native, runtime=runtime,
                   decomposition=dict(shared_final_layer_mass=float(layers[-1]),intermediate_mass=float(layers[:-1].sum()),
                                      max_abs_delta_IC=float(np.abs(delta_ic).max()),mean_abs_delta_IC=float(np.abs(delta_ic).mean()),
                                      max_abs_delta_intermediate=float(np.abs(delta_j).max()),mean_abs_delta_intermediate=float(np.abs(delta_j).mean())),
                   precision=dict(native_fp16_vs_R0_probability_max_abs=float(np.max(np.abs(native_p-probability['R0']))),
                                  native_fp16_vs_R0_logits_max_abs=float(max(np.max(np.abs(native_z-np.stack([t['R0_logits'].numpy() for t in tensors]))),0)),
                                  native_minus_R0_IC_max_abs=float(np.abs(native_ic_delta).max()),native_minus_R0_IC_mean_abs=float(np.abs(native_ic_delta).mean())),
                   generation_details=dict(mean_tokens=float(lengths.mean()),max_tokens=int(lengths.max()),empty_answers=sum(not r['generated_answer'] for r in records),
                                           EOS_count=sum(r['stop_reason']=='eos' for r in records)),
                   supplementary_AUROC={key:{v:pair_auc([r['evaluation'][key] for r in records],[r['scientific_scores'][v]['ic'] for r in records]) for v in ['R0','R2']} for key in ['strict_alias_em_correct','max_alias_rouge_correct']},
                   evaluator_cross_counts={key:{'primary_only':sum(r['correct'] and not r['evaluation'][key] for r in records),
                                                'supplement_only':sum(not r['correct'] and r['evaluation'][key] for r in records)} for key in ['strict_alias_em_correct','max_alias_rouge_correct']},
                   analysis_lock_sha256=hashlib.sha256((ROOT/'capstone/phase4b/analysis_lock_v1.json').read_bytes()).hexdigest(),
                   test_outcomes_accessed=False)
    write(out/'summary.json', summary)
    # Raw questions/answers and individual scores stay in ignored analysis, never compact Git evidence.
    with (out/'per_example.jsonl').open('w') as f:
        for r in records:
            f.write(json.dumps({k:r[k] for k in ['question_id','question','canonical_answer','aliases','generated_answer','generated_token_ids','evaluation','scientific_scores','native_scores','generated_tokens','hit_length_limit']})+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for axis, key, title, limits in [(ax[0],None,'Mean P(Yes): R2 − R0',(-1,1)),(ax[1],'probability_spearman','Cell probability Spearman',(-1,1)),(ax[2],'auroc_delta','Cell AUROC: R2 − R0',(-1,1))]:
        matrix=(probability['R2'].mean(0)-probability['R0'].mean(0)) if key is None else np.array([np.nan if c.get(key) is None else c[key] for c in cells]).reshape(37,6) if key!='auroc_delta' else np.array([c['R2_probability_auroc']-c['R0_probability_auroc'] for c in cells]).reshape(37,6)
        im=axis.imshow(matrix,origin='lower',aspect='auto',cmap='coolwarm',vmin=limits[0],vmax=limits[1]);axis.set(title=title,xlabel='Suffix position',ylabel='Returned entry');axis.set_xticks(range(6),range(-6,0));fig.colorbar(im,ax=axis,shrink=.7)
    fig.suptitle('Qwen development100 — exploratory, fixed R0/R2');fig.savefig(out/'cell_diagnostics.png',dpi=170);plt.close(fig)
    fig, ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    ax[0].scatter(delta_j,delta_ic,c=y,cmap='coolwarm',s=18);xx=np.array([delta_j.min(),delta_j.max()]);ax[0].plot(xx,layers[:-1].sum()*xx,color='black',lw=1);ax[0].set(xlabel='Δ intermediate-only score',ylabel='Δ weighted IC',title='Exact shared-final attenuation')
    ax[1].scatter([r['scientific_scores']['R0']['ic'] for r in records],[r['scientific_scores']['R2']['ic'] for r in records],c=y,cmap='coolwarm',s=18);ax[1].plot([0,1],[0,1],color='black',lw=1);ax[1].set(xlabel='R0 weighted IC',ylabel='R2 weighted IC',title='Same100 answers and lexical labels')
    fig.savefig(out/'attenuation.png',dpi=170);plt.close(fig)
    print(json.dumps({'status':'LOCAL_QWEN_DEV100_AUDIT_AND_ANALYSIS_PASS','records':100,'chunks':4,'primary':summary['primary_R2_minus_R0'],'runtime':runtime},indent=2))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['capture','data','out','saved-analysis']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();analyze(args.capture,args.data,args.out,args.saved_analysis)
