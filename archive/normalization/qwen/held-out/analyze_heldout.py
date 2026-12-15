"""Frozen Qwen test2000 statistics after complete local scientific audit.

Streams selected-state caches; retains only small readout matrices in memory.
Never performs inference, fits parameters or exports per-query outcomes to Git.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from safetensors.torch import load_file
from capstone.phase4b import adapter as a,workflow as w,statistics as stats
from capstone.phase4c.audit_and_analyze import sigmoid,rank_correlation
from capstone.phase32.verify_analysis import pair_auc,pair_bootstrap
from capstone.extension_g import checkpoints as cp
from capstone.phase4d.verify_and_unseal import LOCK_SHA,DATA_SHA


def reconstruct(record,tensors,head,gamma):
    """Independent NumPy float64 check using the unchanged frozen tolerances."""
    h=tensors['hidden_selected'].numpy().astype(np.float64)[:,0]
    assert h.shape==(37,6,2048) and np.isfinite(h).all()
    head=head.numpy().astype(np.float64);gamma=gamma.numpy().astype(np.float64)
    l=np.exp(-(np.arange(37,dtype=float)-36)**2);l/=l.sum()
    t=np.exp(-(np.arange(6,dtype=float)-5)**2);t/=t.sum();weights=l[:,None]*t
    assert abs(math.fsum(weights.ravel())-1)<1e-12
    maximum=dict(margin_absolute_error=0.,margin_tolerance_fraction=0.,sigmoid_error=0.,IC_error=0.,decomposition_error=0.,native_softmax_replay_error=0.)
    for variant in ['R0','R2']:
        x=h.copy()
        if variant=='R2':x[:-1]=h[:-1]/np.sqrt(np.mean(h[:-1]**2,-1,keepdims=True)+1e-6)*gamma
        z=x@head.T;reference=z[...,0]-z[...,1]
        margin=tensors[variant+'_margins'].numpy().astype(float);prob=tensors[variant+'_p_yes'].numpy().astype(float)
        error=np.abs(margin-reference);tolerance=2e-4+2e-5*np.abs(reference)
        assert np.all(error<=tolerance)
        maximum['margin_absolute_error']=max(maximum['margin_absolute_error'],float(error.max()))
        maximum['margin_tolerance_fraction']=max(maximum['margin_tolerance_fraction'],float((error/tolerance).max()))
        difference=float(np.max(np.abs(prob-sigmoid(margin))));assert difference<=2e-7
        maximum['sigmoid_error']=max(maximum['sigmoid_error'],difference)
        independent=math.fsum(float(prob[i,j])*float(weights[i,j]) for i in range(37) for j in range(6))
        difference=abs(independent-record['scientific_scores'][variant]['ic']);assert difference<=1e-12
        maximum['IC_error']=max(maximum['IC_error'],difference)
    for key in ['logits','margins','p_yes']:assert torch.equal(tensors['R0_'+key][-1],tensors['R2_'+key][-1])
    delta=record['scientific_scores']['R2']['ic']-record['scientific_scores']['R0']['ic']
    intermediate=record['scientific_scores']['R2']['intermediate_only']-record['scientific_scores']['R0']['intermediate_only']
    maximum['decomposition_error']=abs(delta-l[:-1].sum()*intermediate);assert maximum['decomposition_error']<=1e-12
    nz=tensors['native_logits_fp16'].numpy().astype(float)
    maximum['native_softmax_replay_error']=float(np.max(np.abs(sigmoid(nz[...,0]-nz[...,1])-tensors['native_p_yes_fp16'].numpy())))
    assert maximum['native_softmax_replay_error']<=.001
    return maximum


def analyze(args):
    torch.set_num_threads(1)
    receipt=json.loads((args.unsealed/'validated_unseal_receipt.json').read_text())
    assert receipt['status']=='QWEN_TEST2000_LOCAL_UNSEAL_ALL_RECORD_SCIENTIFIC_AUDIT_PASS' and receipt['records']==2000
    assert a.sha(ROOT/'capstone/phase4b/analysis_lock_v1.json')==receipt['analysis_lock_sha256']==LOCK_SHA and a.sha(args.data)==DATA_SHA
    if args.out.resolve().is_relative_to(args.unsealed.resolve()) or args.out.resolve().is_relative_to(args.sealed.resolve()):raise ValueError('Analysis outside raw capture')
    cfg,lock,rows=w.rows_for(args.data,'sealed_test');tok=a.tokenizer(args.sealed/'provenance/model_metadata')
    context=load_file(str(args.sealed/'provenance/context.safetensors'));head,gamma=context['head'],context['gamma']
    records=[];probabilities={v:[] for v in ['R0','R2']};margins={v:[] for v in ['R0','R2']};native=[];maxima={};native_difference=dict(probability_max_abs=0.,logit_max_abs=0.,IC_max_abs=0.)
    native_ic_differences=[]
    # No AUROC/statistical outcome analysis until this entire loop passes.
    for row in rows:
        record,tensors=cp.load_record(args.unsealed,row['question_id'])
        w.validate_record(row,record,tensors,head,gamma,tok)
        checked=reconstruct(record,tensors,head,gamma)
        for k,v in checked.items():maxima[k]=max(maxima.get(k,0.),v)
        for v in ['R0','R2']:
            probabilities[v].append(tensors[v+'_p_yes'].numpy().copy());margins[v].append(tensors[v+'_margins'].numpy().copy())
        n=tensors['native_p_yes_fp16'].numpy().astype(float);native.append(n)
        native_difference['probability_max_abs']=max(native_difference['probability_max_abs'],float(np.abs(n-probabilities['R0'][-1]).max()))
        native_difference['logit_max_abs']=max(native_difference['logit_max_abs'],float(np.abs(tensors['native_logits_fp16'].numpy().astype(float)-tensors['R0_logits'].numpy()).max()))
        d=abs(record['native_scores']['ic']-record['scientific_scores']['R0']['ic']);native_ic_differences.append(d);native_difference['IC_max_abs']=max(native_difference['IC_max_abs'],d)
        records.append(record);del tensors
    assert len(records)==2000 and len({r['question_id'] for r in records})==2000
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    a.write_json(args.out/'independent_numpy_scientific_audit.json',dict(status='ALL2000_SECOND_SCIENTIFIC_RECONSTRUCTION_PASS_BEFORE_STATISTICS',records=2000,maxima=maxima,analysis_lock_sha256=LOCK_SHA))
    # Exact frozen definitions; independently replayed via pair-count statistics.
    report=stats.summary(records,'sealed_test');y=np.array([r['correct'] for r in records],bool)
    for method in ['ic','intermediate_only','naive_average','top_right']:
        for v in ['R0','R2']:
            independent=pair_auc(y,[r['scientific_scores'][v][method] for r in records]);saved=report['methods'][method][v+'_auroc']
            assert (independent is None and saved is None) or abs(independent-saved)<1e-12
    ci=pair_bootstrap(y,[r['scientific_scores']['R0']['ic'] for r in records],[r['scientific_scores']['R2']['ic'] for r in records])
    saved=report['primary_R2_minus_R0']['interval95'];assert (ci is None and saved is None) or np.allclose(ci,saved,atol=1e-12,rtol=0)
    probabilities={v:np.stack(x) for v,x in probabilities.items()};margins={v:np.stack(x) for v,x in margins.items()}
    cells=[]
    for i in range(37):
        for j in range(6):
            cell=dict(returned_entry=i,suffix_position=j-6,probability_spearman=rank_correlation(probabilities['R0'][:,i,j],probabilities['R2'][:,i,j]),margin_spearman=rank_correlation(margins['R0'][:,i,j],margins['R2'][:,i,j]))
            for v in ['R0','R2']:
                p,m=probabilities[v][:,i,j],margins[v][:,i,j]
                cell.update({v+'_mean_probability':float(p.mean(dtype=float)),v+'_probability_auroc':pair_auc(y,p),v+'_margin_auroc':pair_auc(y,m),v+'_probability_unique':len(np.unique(p)),v+'_margin_unique':len(np.unique(m)),v+'_saturated_zero':int((p==0).sum()),v+'_saturated_one':int((p==1).sum())})
            cells.append(cell)
    with (args.out/'cell_diagnostics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(cells[0]),lineterminator='\n');writer.writeheader();writer.writerows(cells)
    manifest=json.loads((args.sealed/'manifest.json').read_text());sessions=manifest['sessions'];l,t=a.weights()
    di=np.array([r['scientific_scores']['R2']['ic']-r['scientific_scores']['R0']['ic'] for r in records]);dj=np.array([r['scientific_scores']['R2']['intermediate_only']-r['scientific_scores']['R0']['intermediate_only'] for r in records])
    runtime=dict(model_allocations=sum(s['model_allocations'] for s in sessions),loading_seconds=sum(s['loading_seconds'] for s in sessions),generation_seconds=sum(r['generation_seconds'] for r in records),assessment_seconds=sum(r['assessment_seconds'] for r in records),scientific_CPU_seconds=sum(r['scientific_CPU_seconds'] for r in records),query_compute_seconds=sum(r['query_seconds'] for r in records),peak_allocated_gib=max([s['loading_peak_allocated_bytes'] for s in sessions]+[r['peak_cuda_allocated_bytes'] for r in records])/2**30,peak_reserved_gib=max([s['loading_peak_reserved_bytes'] for s in sessions]+[r['peak_cuda_reserved_bytes'] for r in records])/2**30)
    assert runtime['model_allocations']==1 and runtime['peak_reserved_gib']<13
    native_difference['IC_mean_abs']=float(np.mean(native_ic_differences))
    report.update(negative=int((~y).sum()),analysis_lock_sha256=LOCK_SHA,independent_pairwise_AUROC_and_bootstrap_replay=True,independent_numpy_reconstruction=maxima,native_precision=native_difference,
                  native_fp16_auroc={method:pair_auc(y,[r['native_scores'][method] for r in records]) for method in ['ic','intermediate_only','naive_average','top_right']},runtime=runtime,
                  generation_details=dict(mean_tokens=float(np.mean([r['generated_tokens'] for r in records])),tokens_including_stops=sum(r['generated_tokens'] for r in records),EOS_count=sum(r['stop_reason']=='eos' for r in records),empty_answers=sum(not r['generated_answer'] for r in records)),
                  decomposition=dict(final_layer_mass=float(l[-1]),intermediate_mass=float(l[:-1].sum()),mean_abs_delta_IC=float(np.abs(di).mean()),max_abs_delta_IC=float(np.abs(di).max()),mean_abs_delta_intermediate=float(np.abs(dj).mean()),max_abs_delta_intermediate=float(np.abs(dj).max())),
                  saturation={v:dict(zeros=int((probabilities[v]==0).sum()),ones=int((probabilities[v]==1).sum()),constant_probability_cells=sum(c[v+'_probability_unique']==1 for c in cells),margin_probability_AUROC_differing_cells=None if not y.any() or y.all() else sum(abs(c[v+'_margin_auroc']-c[v+'_probability_auroc'])>1e-12 for c in cells)) for v in ['R0','R2']},
                  supplementary_weighted_AUROC={key:{v:pair_auc([r['evaluation'][key] for r in records],[r['scientific_scores'][v]['ic'] for r in records]) for v in ['R0','R2']} for key in ['strict_alias_em_correct','max_alias_rouge_correct']})
    a.write_json(args.out/'summary.json',report)
    # Private per-query values remain in ignored output; never copy this file to Git.
    with (args.out/'per_example.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,['question_id','primary_correct','strict_alias_correct','max_alias_rouge_correct','generated_tokens','hit_cap','R0_ic','R2_ic','R0_intermediate','R2_intermediate'],lineterminator='\n');writer.writeheader()
        for r in records:writer.writerow(dict(question_id=r['question_id'],primary_correct=r['correct'],strict_alias_correct=r['evaluation']['strict_alias_em_correct'],max_alias_rouge_correct=r['evaluation']['max_alias_rouge_correct'],generated_tokens=r['generated_tokens'],hit_cap=r['hit_length_limit'],R0_ic=r['scientific_scores']['R0']['ic'],R2_ic=r['scientific_scores']['R2']['ic'],R0_intermediate=r['scientific_scores']['R0']['intermediate_only'],R2_intermediate=r['scientific_scores']['R2']['intermediate_only']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.5),layout='constrained')
    matrices=[probabilities['R0'].mean(0),probabilities['R2'].mean(0),probabilities['R2'].mean(0)-probabilities['R0'].mean(0)]
    for ax,matrix,title in zip(axes,matrices,['R0 mean P(Yes)','R2 mean P(Yes)','R2 − R0 mean P(Yes)']):
        diff='−' in title;im=ax.imshow(matrix,origin='lower',aspect='auto',cmap='coolwarm' if diff else 'viridis',vmin=-1 if diff else 0,vmax=1);ax.set(title=title,xlabel='Suffix position',ylabel='Returned entry');ax.set_xticks(range(6),range(-6,0));fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle('Qwen held-out2000 — fixed R0/R2 descriptive readouts');fig.savefig(args.out/'readout_heatmaps.png',dpi=220);fig.savefig(args.out/'readout_heatmaps.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    axes[0].scatter(dj,di,s=5,alpha=.45);xx=np.array([dj.min(),dj.max()]);axes[0].plot(xx,l[:-1].sum()*xx,c='black',lw=1);axes[0].set(xlabel='R2 − R0 intermediate-only',ylabel='R2 − R0 weighted IC',title='Exact scalar attenuation; no fitted slope')
    axes[1].scatter([r['scientific_scores']['R0']['ic'] for r in records],[r['scientific_scores']['R2']['ic'] for r in records],s=5,alpha=.45);axes[1].plot([0,1],[0,1],c='black',lw=1);axes[1].set(xlabel='R0 weighted IC',ylabel='R2 weighted IC',title='Shared answers/labels/states within Qwen')
    fig.savefig(args.out/'attenuation_and_scores.png',dpi=220);fig.savefig(args.out/'attenuation_and_scores.pdf');plt.close(fig)
    print(json.dumps(dict(status='QWEN_TEST2000_LOCKED_ANALYSIS_AND_INDEPENDENT_REPLAY_PASS',n=2000,primary=report['primary_R2_minus_R0'],runtime=runtime),indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['unsealed','sealed','data','out']:p.add_argument('--'+name,type=Path,required=True)
    analyze(p.parse_args())
