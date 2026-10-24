"""Authorized held-out CPU audit and descriptive supplements; no inference or fitting.

The frozen primary analysis stays in phase32/test_workflow/test_statistics.py.
This separate script checks it independently and adds previously specified diagnostics.
Raw questions, references, answers and query-level scores remain outside Git.
"""
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from capstone.extension_g import checkpoints as cp, readouts as g
from capstone.phase32.test_workflow.runner import metadata,HERE
from capstone.phase32.analyze_development import auc,quantiles,rho,rank_changes,csv_write
from capstone.phase32.verify_analysis import pair_auc,pair_bootstrap
from capstone.triviaqa_v2 import workflow as w
NAMES=['R0','R1','R2','R3']

def digest_tree(base):
    return {str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}

def equal_metric(a,b):
    return (a is None and b is None) or (a is not None and b is not None and abs(a-b)<1e-12)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unsealed',type=Path,required=True);p.add_argument('--encrypted',type=Path,required=True)
    p.add_argument('--analysis',type=Path,required=True);p.add_argument('--authorize-test-analysis',action='store_true')
    a=p.parse_args()
    if not a.authorize_test_analysis:raise ValueError('Explicit authorized analysis flag required')
    protocol,expected,lock=metadata();torch.set_num_threads(1)
    receipt=json.loads((a.unsealed/'validated_unseal_receipt.json').read_text())
    assert receipt['status']=='AUTHORIZED_TEST2000_UNSEAL_SCIENTIFIC_VALIDATION_PASS' and receipt['records']==2000
    summary=json.loads((a.analysis/'test_summary.json').read_text())
    assert summary['n']==2000 and summary['analysis_lock_sha256']==w.sha(HERE/'code_analysis_lock_v1.json')
    before=digest_tree(a.unsealed);enc_before=digest_tree(a.encrypted)
    from safetensors.torch import load_file
    weights=load_file(str(a.encrypted/'provenance/readout_context/weights.safetensors'))
    head=weights['yes_no_head_rows_fp16'].double();gamma=weights['final_rmsnorm_weight_fp16'].double()
    fit=json.loads((ROOT/protocol['temperature_file']).read_text());temp=torch.tensor(fit['temperatures_applied_float32']).double()
    records=[];prob={n:[] for n in NAMES};margin={n:[] for n in NAMES};rms=[]
    errors={'original_ic':0.,'original_probability_CPU_replay':0.,'margin_fp64':{n:0. for n in NAMES},'scientific_ic':{n:0. for n in NAMES},'sigmoid_fp64':{n:0. for n in NAMES}}
    lw=np.array([math.exp(-(32-i)**2) for i in range(33)]);lw/=sum(lw)
    tw=np.array([math.exp(-(2-i)**2) for i in range(3)]);tw/=sum(tw)
    assert abs(sum(lw)-1)<1e-15 and abs(sum(tw)-1)<1e-15
    ids=[e['question_id'] for e in expected]
    assert {p.name for p in (a.unsealed/'records').iterdir()}==set(ids)
    for e in expected:
        r,t=cp.load_record(a.unsealed,e['question_id']);records.append(r)
        assert all(r[k]==v for k,v in e.items()) and r['role']=='sealed_test'
        assert r['temperature_sha256']==protocol['temperature_sha256']
        assert r['state_sha256']==g.tensor_sha(t['hidden_selected'])
        assert t['hidden_selected'].shape==(33,1,3,3072) and t['hidden_selected'].dtype==torch.float16
        h=t['hidden_selected'].squeeze(1).double();norm=h[:-1]/(h[:-1].square().mean(-1,keepdim=True)+1e-5).sqrt()
        rms.append((h.square().mean(-1)+1e-5).sqrt().numpy())
        scalar=math.fsum(float(t['p_yes_layer_selected'][l,j])*lw[l]*tw[j] for l in range(33) for j in range(3))
        errors['original_ic']=max(errors['original_ic'],abs(scalar-r['ic']));assert abs(scalar-r['ic'])<=1e-12
        error=float((torch.softmax(t['yes_no_logits_selected'],dim=-1)[:,:,0].double()-t['p_yes_layer_selected']).abs().max())
        errors['original_probability_CPU_replay']=max(errors['original_probability_CPU_replay'],error);assert error<=.001
        for n in NAMES:
            m=t[n+'_margins'];pr=t[n+'_p_yes'];assert m.shape==pr.shape==(33,3)
            if n=='R3':ref=t['R0_margins'].double()/temp[:,None]
            else:
                transformed=h if n=='R0' else torch.cat([norm if n=='R1' else norm*gamma,h[-1:]])
                logits=transformed@head.T;ref=logits[:,:,0]-logits[:,:,1]
            assert torch.allclose(m.double(),ref,rtol=2e-7 if n=='R3' else 2e-5,atol=2e-7 if n=='R3' else 2e-4)
            errors['margin_fp64'][n]=max(errors['margin_fp64'][n],float((m.double()-ref).abs().max()))
            pe=float((pr.double()-torch.sigmoid(m.double())).abs().max());assert pe<=2e-7
            errors['sigmoid_fp64'][n]=max(errors['sigmoid_fp64'][n],pe)
            ic=math.fsum(float(pr[l,j])*lw[l]*tw[j] for l in range(33) for j in range(3));ie=abs(ic-r['scientific_scores'][n]['ic']);assert ie<=1e-12
            errors['scientific_ic'][n]=max(errors['scientific_ic'][n],ie)
            assert torch.equal(m[-1],t['R0_margins'][-1]) and torch.equal(pr[-1],t['R0_p_yes'][-1])
            assert float(pr[-1,-1])==r['scientific_scores'][n]['top_right']
            assert torch.isfinite(pr).all() and ((pr>=0)&(pr<=1)).all()
            margin[n].append(m.numpy());prob[n].append(pr.numpy())
    y=np.array([r['correct'] for r in records],bool);rms=np.stack(rms)
    margin={n:np.stack(v) for n,v in margin.items()};prob={n:np.stack(v) for n,v in prob.items()}
    scores={n:{k:np.array([r['scientific_scores'][n][k] for r in records]) for k in ['ic','naive_average','top_right']} for n in NAMES}
    for row in summary['methods']:
        for key in scores[row['variant']]:assert equal_metric(pair_auc(y,scores[row['variant']][key]),row[key+'_auroc'])
    interval=pair_bootstrap(y,scores['R0']['ic'],scores['R2']['ic'])
    saved_interval=summary['primary_R2_minus_R0']['interval95']
    assert (interval is None and saved_interval is None) or (interval is not None and saved_interval is not None and np.allclose(interval,saved_interval,rtol=0,atol=1e-12))
    assert equal_metric(pair_auc(y,[r['ic'] for r in records]),summary['original_FP16_IC_auroc'])
    layers=[];cells=[];saturation={}
    for n in NAMES:
        saturation[n]={'zeros':int((prob[n]==0).sum()),'ones':int((prob[n]==1).sum()),'cells':int(prob[n].size)}
        for l in range(33):
            layers.append({'variant':n,'returned_entry':l,'margin_rms':float(np.sqrt(np.mean(margin[n][:,l].astype(float)**2))),'mean_PYES':float(prob[n][:,l].mean(dtype=float)),'state_rms_mean':float(rms[:,l].mean()),'layer_weight':float(lw[l]),'mean_IC_contribution':float(lw[l]*np.mean(prob[n][:,l].astype(float)@tw)),'mean_abs_IC_contribution_change_vs_R0':float(lw[l]*np.mean(np.abs((prob[n][:,l].astype(float)-prob['R0'][:,l].astype(float))@tw)))})
            for j in range(3):
                mc=rank_changes(margin['R0'][:,l,j],margin[n][:,l,j]);pc=rank_changes(prob['R0'][:,l,j],prob[n][:,l,j])
                if n=='R3':assert mc['strict_order_reversals']==pc['strict_order_reversals']==0
                cells.append({'variant':n,'returned_entry':l,'relative_token':j-3,'probability_auroc':pair_auc(y,prob[n][:,l,j]),'margin_auroc':pair_auc(y,margin[n][:,l,j]),'margin_spearman_vs_R1':rho(margin['R1'][:,l,j],margin[n][:,l,j]),'state_RMS_coefficient_variation':float(rms[:,l,j].std()/rms[:,l,j].mean()),'probability_unique':len(np.unique(prob[n][:,l,j])),**{'margin_'+k:v for k,v in mc.items()},**{'probability_'+k:v for k,v in pc.items()}})
    evaluators={}
    for key in ['primary_rouge_correct','strict_alias_em_correct','max_alias_rouge_correct']:
        z=np.array([r['evaluation'][key] for r in records],bool)
        evaluators[key]={'correct':int(z.sum()),'accuracy':float(z.mean()),'disagreements_with_primary':int((z!=y).sum()),'primary_only':int((y&~z).sum()),'supplement_only':int((~y&z).sum()),'IC_AUROC':{n:pair_auc(z,scores[n]['ic']) for n in NAMES}}
    words=np.array([len(r['generated_answer'].split()) for r in records]);caps=np.array([r['hit_length_limit'] for r in records],bool)
    manifest=json.loads((a.encrypted/'manifest.json').read_text());assert len(manifest['sessions'])==1 and manifest['sessions'][0]['pending']==2000 and manifest['sessions'][0]['model_allocations']==1
    supplement={'status':'TEST2000_INDEPENDENT_AUDIT_AND_FROZEN_ANALYSIS_REPLAY_PASS','n':2000,'independent_errors':errors,'pair_matrix_bootstrap_interval95':interval,'final_row_bitwise_invariant':True,'common_answer_label_state_cache':True,'fitting_or_tuning':False,'saturation':saturation,'evaluators':evaluators,'max_alias_token_f1_continuous_mean':float(np.mean([r['evaluation']['max_alias_token_f1'] for r in records])),'generation':{'tokens':quantiles([r['generated_tokens'] for r in records]),'words':quantiles(words),'cap_count':int(caps.sum()),'capped_primary_correct':int(y[caps].sum()),'eos_count':sum(r['stop_reason']=='eos' for r in records),'over20_words':int((words>20).sum()),'over20_words_primary_correct':int(y[words>20].sum()),'multiline':sum('\n' in r['generated_answer'] for r in records)},'runtime':{'generation_seconds':sum(r['generation_seconds'] for r in records),'assessment_seconds':sum(r['scoring_seconds'] for r in records),'scientific_CPU_seconds':sum(r['scientific_CPU_seconds'] for r in records),'peak_allocated_GiB':max(r['peak_cuda_allocated_bytes'] for r in records)/2**30,'peak_reserved_GiB':max(r['peak_cuda_reserved_bytes'] for r in records)/2**30,'session':manifest['sessions'][0]},'attenuation':{'layer_weights':lw.tolist(),'token_weights':tw.tolist(),'final_row_weight':float(lw[-1]),'top_right_cell_weight':float(lw[-1]*tw[-1])},'R3_cellwise':{k:sum(c[k] for c in cells if c['variant']=='R3') for k in ['margin_strict_order_reversals','probability_strict_order_reversals','probability_ties_created','probability_ties_broken']},'raw_artifact_bytes_unchanged':True,'scientific_lock_sha256':w.sha(HERE/'code_analysis_lock_v1.json')}
    supplement['original_FP16_diagnostics']={'AUROC':{k:pair_auc(y,[r[k] for r in records]) for k in ['ic','naive_average','top_right']},'scientific_R0_minus_original_IC':quantiles(scores['R0']['ic']-np.array([r['ic'] for r in records])),'max_absolute_IC_difference':float(np.max(np.abs(scores['R0']['ic']-np.array([r['ic'] for r in records]))))}
    assert before==digest_tree(a.unsealed) and enc_before==digest_tree(a.encrypted)
    w.write_json(a.analysis/'independent_supplement.json',supplement);csv_write(a.analysis/'layer_summary.csv',layers);csv_write(a.analysis/'independent_cell_diagnostics.csv',cells)
    per=[]
    for i,r in enumerate(records):per.append({'question_id':r['question_id'],'primary_correct':r['correct'],'strict_alias_correct':r['evaluation']['strict_alias_em_correct'],'max_alias_rouge_correct':r['evaluation']['max_alias_rouge_correct'],'generated_tokens':r['generated_tokens'],'answer_words':int(words[i]),'capped':bool(caps[i]),'original_FP16_IC':r['ic'],**{n+'_'+k:float(v[i]) for n in NAMES for k,v in scores[n].items()}})
    csv_write(a.analysis/'per_example.csv',per)
    np.savez_compressed(a.analysis/'plot_arrays.npz',labels=y,**{n+'_ic':scores[n]['ic'] for n in NAMES},**{n+'_p_yes':prob[n] for n in NAMES},**{n+'_margins':margin[n] for n in NAMES})
    print(json.dumps({'status':supplement['status'],'n':2000,'independent_errors':errors,'runtime':supplement['runtime']},indent=2))

if __name__=='__main__':main()
