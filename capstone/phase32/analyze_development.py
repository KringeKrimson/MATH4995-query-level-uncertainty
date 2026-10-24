"""CPU-only development500 audit and exploratory analysis. Never reads test input."""
import argparse,csv,hashlib,json,math,os,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from capstone.extension_g import development as d
from capstone.triviaqa_v2 import workflow as w
NAMES=['R0','R1','R2','R3']
SEED='MATH4995-G-v1-2026-10-24'

def ranks(a):
    a=np.asarray(a);order=np.argsort(a,kind='stable');x=a[order];start=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1];end=np.r_[start[1:],len(a)]
    result=np.empty(len(a),dtype=float);result[order]=np.repeat((start+end+1)/2,end-start);return result

def auc(y,s):
    y=np.asarray(y,dtype=bool);p=int(y.sum());n=len(y)-p
    if not p or not n:return None
    return float((ranks(s)[y].sum()-p*(p+1)/2)/(p*n))

def auc_pairs(y,s):
    a=np.asarray(s)[np.asarray(y,dtype=bool)];b=np.asarray(s)[~np.asarray(y,dtype=bool)]
    return None if not len(a) or not len(b) else float(np.mean((a[:,None]>b[None,:])+0.5*(a[:,None]==b[None,:])))

def rho(a,b):
    a=ranks(a);b=ranks(b);a-=a.mean();b-=b.mean();v=np.sqrt(np.dot(a,a)*np.dot(b,b));return None if v==0 else float(np.dot(a,b)/v)

def bootstrap(y,a,b,replicates=10000):
    y=np.asarray(y,dtype=bool);p=np.flatnonzero(y);n=np.flatnonzero(~y)
    if not len(p) or not len(n):return {'estimate':None,'interval95':None,'reason':'One class; no replacement cohort'}
    rng=np.random.Generator(np.random.PCG64(4995));labels=np.r_[np.ones(len(p),bool),np.zeros(len(n),bool)];delta=[]
    for _ in range(replicates):
        ix=np.r_[rng.choice(p,len(p),replace=True),rng.choice(n,len(n),replace=True)];delta.append(auc(labels,np.asarray(b)[ix])-auc(labels,np.asarray(a)[ix]))
    return {'estimate':auc(y,b)-auc(y,a),'interval95':np.quantile(delta,[.025,.975]).tolist(),'replicates':replicates,'seed':4995,'rng':'NumPy PCG64','method':'paired correctness-class-stratified query percentile bootstrap','interpretation':'Exploratory development only; conditions on observed class counts. Frozen test primary contrast unchanged.'}

def quantiles(a):
    a=np.asarray(a,dtype=float);return {'min':float(a.min()),'q05':float(np.quantile(a,.05)),'median':float(np.median(a)),'q95':float(np.quantile(a,.95)),'max':float(a.max()),'mean':float(a.mean()),'sd_population':float(a.std())}

def rank_changes(a,b):
    i,j=np.triu_indices(len(a),1);aa=np.sign(np.asarray(a)[i]-np.asarray(a)[j]);bb=np.sign(np.asarray(b)[i]-np.asarray(b)[j])
    return {'spearman':rho(a,b),'strict_order_reversals':int(np.sum(aa*bb<0)),'ties_created':int(np.sum((aa!=0)&(bb==0))),'ties_broken':int(np.sum((aa==0)&(bb!=0))),'ties_both':int(np.sum((aa==0)&(bb==0))),'pairs':len(i)}

def csv_write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path,default=ROOT/'outputs/phase31-development-input/development-questions.jsonl');args=p.parse_args()
    if args.out.resolve().is_relative_to(args.base.resolve()):raise ValueError('Analysis outside raw output')
    args.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    before={str(p.relative_to(args.base)):w.sha(p) for p in args.base.rglob('*') if p.is_file()}
    lock,rows,temp=d.setup(args.data);cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    standard=d.audit(args.base,args.data,rows,cfg,temp,tok)
    manifest=json.loads((args.base/'manifest.json').read_text());runtime=json.loads((args.base/'provenance/runtime.json').read_text())
    assert runtime['git_commit']=='36702cb48b573bf4c287ac7eafe17c6eeec64489'
    assert manifest['identity']['versions']=={'torch':'2.6.0+cu124','transformers':'4.49.0','numpy':'1.26.4','tokenizers':'0.21.4','accelerate':'1.4.0','huggingface-hub':'0.36.2'}
    assert manifest['identity']['python'].startswith('3.11.13')
    assert len(manifest['sessions'])==1 and manifest['sessions'][0]['pending']==500 and manifest['sessions'][0]['model_allocations']==1
    assert len(list((args.base/'chunks').glob('*.zip')))==len(list((args.base/'chunks').glob('*.json')))==20
    ids=[r['question_id'] for r in rows]
    for index in range(20):
        expected={str(p.relative_to(args.base)):w.sha(p) for q in ids[index*25:(index+1)*25] for p in (args.base/'records'/q).iterdir()}
        with zipfile.ZipFile(args.base/'chunks'/f'chunk-{index:03d}.zip') as z:
            assert len(z.namelist())==len(set(z.namelist()))==50 and set(z.namelist())==set(expected) and z.testzip() is None
            assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in expected.items())
    records=[];margins={n:[] for n in NAMES};probs={n:[] for n in NAMES};rms=[];max_ic=0.;max_orig_probability=0.
    from safetensors.torch import load_file
    context=load_file(str(args.base/'provenance/readout_context/weights.safetensors'));head64=context['yes_no_head_rows_fp16'].double();gamma64=context['final_rmsnorm_weight_fp16'].double()
    max_margin_error={n:0. for n in NAMES};max_scientific_ic_error={n:0. for n in NAMES};max_scientific_sigmoid_error={n:0. for n in NAMES}
    for row in rows:
        r,t=d.load_record(args.base,row['question_id']);records.append(r)
        assert r['partition']=='development' and r['role']=='development_only'
        for name in NAMES:margins[name].append(t[name+'_margins'].numpy());probs[name].append(t[name+'_p_yes'].numpy())
        rms.append((t['hidden_selected'].squeeze(1).double().square().mean(-1)+1e-5).sqrt().numpy())
        lw=[math.exp(-(32-i)**2) for i in range(33)];lw=[v/sum(lw) for v in lw];tw=[math.exp(-(2-i)**2) for i in range(3)];tw=[v/sum(tw) for v in tw]
        value=math.fsum(float(t['p_yes_layer_selected'][l,j])*lw[l]*tw[j] for l in range(33) for j in range(3));max_ic=max(max_ic,abs(value-r['ic']));assert abs(value-r['ic'])<=1e-12
        error=(torch.softmax(t['yes_no_logits_selected'],dim=-1)[:,:,0].double()-t['p_yes_layer_selected']).abs().max().item();max_orig_probability=max(max_orig_probability,error);assert error<=.001
        hidden=t['hidden_selected'].squeeze(1).double();normalized=hidden[:-1]/(hidden[:-1].square().mean(-1,keepdim=True)+1e-5).sqrt()
        for name in NAMES:
            if name=='R3':expected=t['R0_margins'].double()/temp.double()[:,None]
            else:
                transformed=hidden if name=='R0' else torch.cat([normalized if name=='R1' else normalized*gamma64,hidden[-1:]])
                logit=transformed@head64.T;expected=logit[:,:,0]-logit[:,:,1]
            max_margin_error[name]=max(max_margin_error[name],float((t[name+'_margins'].double()-expected).abs().max()))
            max_scientific_sigmoid_error[name]=max(max_scientific_sigmoid_error[name],float((t[name+'_p_yes'].double()-torch.sigmoid(t[name+'_margins'].double())).abs().max()))
            check=math.fsum(float(t[name+'_p_yes'][l,j])*lw[l]*tw[j] for l in range(33) for j in range(3));diff=abs(check-r['scientific_scores'][name]['ic']);max_scientific_ic_error[name]=max(max_scientific_ic_error[name],diff);assert diff<=1e-12
    margins={n:np.stack(v) for n,v in margins.items()};probs={n:np.stack(v) for n,v in probs.items()};rms=np.stack(rms)
    y=np.array([r['correct'] for r in records],dtype=bool);scores={n:{k:np.array([r['scientific_scores'][n][k] for r in records]) for k in ['ic','naive_average','top_right']} for n in NAMES};original=np.array([r['ic'] for r in records])
    for name in NAMES:
        assert np.array_equal(margins[name][:,-1],margins['R0'][:,-1]) and np.array_equal(probs[name][:,-1],probs['R0'][:,-1])
        for key in scores[name]:
            first=auc(y,scores[name][key]);second=auc_pairs(y,scores[name][key]);assert (first is None and second is None) or abs(first-second)<1e-12
    primary=bootstrap(y,scores['R0']['ic'],scores['R2']['ic']);methods=[];cells=[];layers=[];coverage={};saturation={};ranking={}
    layer_weights=np.exp(-np.square(np.arange(33,dtype=float)-32));layer_weights/=layer_weights.sum();token_weights=np.exp(-np.square(np.arange(3,dtype=float)-2));token_weights/=token_weights.sum()
    tiekeys=[hashlib.sha256((SEED+':'+q).encode()).hexdigest() for q in ids];k=125
    for name in NAMES:
        methods.append({'variant':name,**{key+'_auroc':auc(y,scores[name][key]) for key in scores[name]}})
        chosen=sorted(range(500),key=lambda i:(-scores[name]['ic'][i],tiekeys[i]))[:k];coverage[name]={'k':k,'coverage':.25,'accepted_errors':int((~y[chosen]).sum()),'accepted_error_rate':float((~y[chosen]).mean())};coverage[name]['_indices']=set(chosen)
        saturation[name]={'zero_cells':int((probs[name]==0).sum()),'one_cells':int((probs[name]==1).sum()),'total_cells':probs[name].size,'score_distribution':{key:quantiles(s) for key,s in scores[name].items()}}
        ranking[name]=rank_changes(scores['R0']['ic'],scores[name]['ic'])
        for l in range(33):
            layers.append({'variant':name,'returned_entry':l,'margin_rms_over_queries_tokens':float(np.sqrt(np.mean(margins[name][:,l].astype(float)**2))),'margin_mean':float(margins[name][:,l].mean(dtype=float)),'margin_sd':float(margins[name][:,l].std(dtype=float)),'state_rms_mean':float(rms[:,l].mean()),'state_rms_sd':float(rms[:,l].std()),'mean_p_yes':float(probs[name][:,l].mean(dtype=float)),'attenuation_layer_weight':float(layer_weights[l]),'mean_IC_contribution':float(layer_weights[l]*np.mean(probs[name][:,l].astype(float)@token_weights)),'mean_abs_IC_contribution_change_vs_R0':float(layer_weights[l]*np.mean(np.abs((probs[name][:,l].astype(float)-probs['R0'][:,l].astype(float))@token_weights)))})
            for j in range(3):
                change=rank_changes(probs['R0'][:,l,j],probs[name][:,l,j]);mc=rank_changes(margins['R0'][:,l,j],margins[name][:,l,j])
                if name=='R3':assert mc['strict_order_reversals']==change['strict_order_reversals']==0
                cells.append({'variant':name,'returned_entry':l,'relative_token':j-3,'probability_auroc':auc(y,probs[name][:,l,j]),'margin_auroc':auc(y,margins[name][:,l,j]),'mean_p_yes':float(probs[name][:,l,j].mean(dtype=float)),'margin_spearman_vs_R1':rho(margins['R1'][:,l,j],margins[name][:,l,j]),'state_RMS_coefficient_variation':float(rms[:,l,j].std()/rms[:,l,j].mean()),'margin_rms':float(np.sqrt(np.mean(margins[name][:,l,j].astype(float)**2))),'zero_count':int((probs[name][:,l,j]==0).sum()),'one_count':int((probs[name][:,l,j]==1).sum()),'probability_unique':int(len(np.unique(probs[name][:,l,j]))),**{'probability_'+key:value for key,value in change.items()},**{'margin_'+key:value for key,value in mc.items()}})
    for name in NAMES:
        overlap=len(coverage[name]['_indices']&coverage['R0']['_indices']);coverage[name].update(overlap_with_R0=overlap,churn_from_R0=1-overlap/k)
    for value in coverage.values():del value['_indices']
    evaluators={}
    for name,key in [('primary_canonical_rouge','primary_rouge_correct'),('strict_alias_em','strict_alias_em_correct'),('max_alias_rouge','max_alias_rouge_correct')]:
        target=np.array([r['evaluation'][key] for r in records],dtype=bool);evaluators[name]={'correct':int(target.sum()),'accuracy':float(target.mean()),'disagreements_with_primary':int(np.sum(target!=y)),'R0_R3_IC_auroc':{n:auc(target,scores[n]['ic']) for n in NAMES}}
    lengths=[r['generated_tokens'] for r in records];words=[len(r['generated_answer'].split()) for r in records]
    summary={'status':'DEVELOPMENT500_INDEPENDENT_AUDIT_AND_EXPLORATORY_ANALYSIS_PASS','n':500,'positive':int(y.sum()),'negative':int((~y).sum()),'accuracy':float(y.mean()),'methods':methods,'primary_R2_minus_R0':primary,'original_FP16_IC_auroc':auc(y,original),'scientific_R0_minus_original_FP16_IC':quantiles(scores['R0']['ic']-original),'coverage25_percent':coverage,'aggregate_rank_changes_vs_R0':ranking,'saturation_and_score_distributions':saturation,'evaluators':evaluators,'token_f1_mean_continuous':float(np.mean([r['evaluation']['max_alias_token_f1'] for r in records])),'generation':{'tokens':quantiles(lengths),'answer_words':quantiles(words),'cap_count':sum(r['hit_length_limit'] for r in records),'eos_count':sum(r['stop_reason']=='eos' for r in records),'multi_line_count':sum('\n' in r['generated_answer'] for r in records),'over20_words_count':sum(n>20 for n in words),'verbosity_definition':'Descriptive word counts only; >20 whitespace-separated words and multiple lines are fixed reporting flags, not exclusions or evaluator changes.'},'runtime':{'generation_seconds':sum(r['generation_seconds'] for r in records),'assessment_seconds':sum(r['scoring_seconds'] for r in records),'scientific_CPU_seconds':sum(r['scientific_CPU_seconds'] for r in records),'peak_allocated_gib':max(r['peak_cuda_allocated_bytes'] for r in records)/2**30,'peak_reserved_gib':max(r['peak_cuda_reserved_bytes'] for r in records)/2**30,'session':manifest['sessions'][0]},'independent_checks':{'standard':standard,'max_original_IC_scalar_error':max_ic,'max_original_logit_to_CPU_probability_error':max_orig_probability,'max_scientific_margin_absolute_error_vs_FP64':max_margin_error,'max_scientific_IC_scalar_error':max_scientific_ic_error,'max_scientific_sigmoid_error':max_scientific_sigmoid_error,'chunks':20,'query_members':1000,'final_row_bitwise_invariant':True,'raw_bytes_unchanged':True},'temperature_sha256':lock['temperature_sha256'],'analysis_source_sha256':w.sha(Path(__file__)),'test_accessed':False,'fitting_or_tuning_performed':False,'heldout_primary_unchanged':True,'fixed_attenuation':{'layer_weights':layer_weights.tolist(),'token_weights':token_weights.tolist(),'final_row_weight':float(layer_weights[-1]),'top_right_cell_weight':float(layer_weights[-1]*token_weights[-1])},'cellwise_R3_vs_R0':{'strict_margin_order_reversals':sum(c['margin_strict_order_reversals'] for c in cells if c['variant']=='R3'),'strict_probability_order_reversals':sum(c['probability_strict_order_reversals'] for c in cells if c['variant']=='R3'),'probability_ties_created':sum(c['probability_ties_created'] for c in cells if c['variant']=='R3'),'probability_ties_broken':sum(c['probability_ties_broken'] for c in cells if c['variant']=='R3')}}
    assert before=={str(p.relative_to(args.base)):w.sha(p) for p in args.base.rglob('*') if p.is_file()}
    w.write_json(args.out/'summary.json',summary);csv_write(args.out/'method_comparison.csv',methods);csv_write(args.out/'cell_diagnostics.csv',cells);csv_write(args.out/'layer_summary.csv',layers)
    per=[]
    for i,r in enumerate(records):per.append({'question_id':r['question_id'],'primary_correct':r['correct'],'strict_correct':r['evaluation']['strict_alias_em_correct'],'max_alias_rouge_correct':r['evaluation']['max_alias_rouge_correct'],'generated_tokens':r['generated_tokens'],'answer_words':words[i],'capped':r['hit_length_limit'],'original_FP16_IC':r['ic'],**{n+'_'+key:float(s[i]) for n in NAMES for key,s in scores[n].items()}})
    csv_write(args.out/'per_example.csv',per)
    np.savez_compressed(args.out/'plot_arrays.npz',labels=y,**{n+'_ic':scores[n]['ic'] for n in NAMES},**{n+'_p_yes':probs[n] for n in NAMES},**{n+'_margins':margins[n] for n in NAMES})
    print(json.dumps({k:summary[k] for k in ['status','positive','negative','accuracy','methods','primary_R2_minus_R0','runtime']},indent=2))
if __name__=='__main__':main()
