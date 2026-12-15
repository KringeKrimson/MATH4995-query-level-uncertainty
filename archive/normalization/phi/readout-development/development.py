"""Prepared development-only500 workflow. Explicit future GPU approval required."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from capstone.triviaqa_v2 import workflow as w
from capstone.extension_g import readouts as g,reference as ref
from capstone.extension_g.checkpoints import load_record,save_record,pack_chunk,verify_chunk
from capstone.kaggle.support import export_readout_context,sha,write_json
PROTOCOL=ROOT/'capstone/phase31/development_protocol_v1.json'

def setup(data):
    lock=json.loads(PROTOCOL.read_text());manifest=json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text())
    scientific_protocol=json.loads((ROOT/'capstone/phase3/protocol_v1.json').read_text())
    if scientific_protocol['cohort_manifest_sha256']!=sha(ROOT/'capstone/phase3/cohort_manifest_v1.json') or scientific_protocol['baseline_protocol_sha256']!=sha(ROOT/'capstone/triviaqa_v2/protocol.json'):raise ValueError('Frozen scientific/baseline protocol changed')
    if sha(ROOT/'capstone/phase3/cohort_manifest_v1.json')!=lock['cohort_manifest_sha256'] or sha(data)!=lock['data_sha256'] or lock['queries']!=500 or lock['role']!='development_only':raise ValueError('Development cohort lock')
    rows=w.read_jsonl(data);expected=[r for r in manifest['assignments'] if r['partition']=='development']
    required={'question_id','question','question_sha256','component_id','partition','source_split','canonical_answer','aliases','normalized_aliases'}
    if len(rows)!=500 or len({r['question_id'] for r in rows})!=500:raise ValueError('Exactly500 development IDs')
    for r,e in zip(rows,expected):
        if set(r)!=required or any(r[k]!=v for k,v in e.items()) or w.question_key(r['question'])!=r['question_sha256']:raise ValueError('Development membership/schema; test/reference inputs forbidden')
    fit_path=ROOT/lock['temperature_file']
    if sha(fit_path)!=lock['temperature_sha256']:raise ValueError('Frozen reference temperature checksum')
    fit=json.loads(fit_path.read_text());refids=[r['question_id'] for r in manifest['assignments'] if r['partition']=='reference']
    if fit['kind']!='FROZEN_REFERENCE_500' or fit['labels_used'] or fit['query_ids']!=refids or fit['provenance']['partition']!='reference' or fit['provenance']['cohort_manifest_sha256']!=lock['cohort_manifest_sha256']:raise ValueError('Reference-only fitted provenance')
    t=torch.tensor(fit['temperatures_applied_float32'],dtype=torch.float32)
    if t.shape!=(33,) or not torch.isfinite(t).all() or not (t>0).all() or t[-1]!=1:raise ValueError('Frozen positive temperatures')
    return lock,rows,t

def identity(data):
    ident=ref.identity(data);ident['role']='G_DEVELOPMENT_ONLY_500';ident['temperature_sha256']=sha(ROOT/json.loads(PROTOCOL.read_text())['temperature_file'])
    del ident['no_answers_labels_or_development_test']
    ident['shared_answer_label_state_cache']=True;ident['no_test_input_or_inference']=True
    ident['scientific_backend']='CPU torch float32 one thread; active FP16 head upcast; frozen reference temperatures; float64 aggregation'
    for p in [Path(__file__),PROTOCOL,ROOT/json.loads(PROTOCOL.read_text())['temperature_file']]:ident['source_sha256'][str(p.relative_to(ROOT))]=sha(p)
    return ident

def readout_cache(states,head,gamma,temperatures):
    result=g.scientific_readouts(states,head,gamma,temperatures);tensors={};scores={}
    for name,r in result.items():
        tensors[name+'_margins']=r['margins'];tensors[name+'_p_yes']=r['p_yes']
        scores[name]={k:r[k] for k in ['ic','naive_average','top_right','saturated_zero','saturated_one']}
    return scores,tensors

def validate_record(row,r,t,cfg,head,gamma,temperatures,plan=None):
    import math
    w.validate_complete_record(row,r,t,cfg,plan)
    if r['role']!='development_only' or r['temperature_sha256']!=json.loads(PROTOCOL.read_text())['temperature_sha256'] or r['state_sha256']!=g.tensor_sha(t['hidden_selected']):raise ValueError('Shared development cache/temperature provenance')
    lw,tw=g.weights(33);h=t['hidden_selected'].squeeze(1).double();w64=head.double();gamma64=gamma.double()
    # Independent mathematical references; only saved R0 margins feed the
    # fixed R3 division check, avoiding amplification of projection roundoff.
    norm=h[:-1]/(h[:-1].square().mean(-1,keepdim=True)+1e-5).sqrt()
    for name in ['R0','R1','R2','R3']:
        margin=t[name+'_margins'];prob=t[name+'_p_yes'];score=r['scientific_scores'][name]
        if margin.shape!=(33,3) or margin.dtype!=torch.float32 or prob.shape!=(33,3) or prob.dtype!=torch.float32 or not torch.isfinite(margin).all() or not torch.isfinite(prob).all() or not ((prob>=0)&(prob<=1)).all():raise ValueError('Scientific matrix contract')
        if not torch.equal(prob[-1],t['R0_p_yes'][-1]) or not torch.equal(margin[-1],t['R0_margins'][-1]):raise ValueError('Final scientific row changed')
        if name!='R3':
            transformed=h if name=='R0' else torch.cat([norm if name=='R1' else norm*gamma64,h[-1:]])
            logits=transformed@w64.T;expected=logits[:,:,0]-logits[:,:,1]
            if not torch.allclose(margin.double(),expected,rtol=2e-5,atol=2e-4):raise ValueError('Independent raw/RMS/gamma projection')
        else:
            expected=t['R0_margins'].double()/temperatures.double()[:,None]
            if not torch.allclose(margin.double(),expected,rtol=2e-7,atol=2e-7):raise ValueError('Independent positive temperature division')
        # Stable float64 sigmoid reference; float32 under/overflow ties allowed.
        expected_prob=torch.sigmoid(margin.double())
        if (prob.double()-expected_prob).abs().max().item()>2e-7:raise ValueError('Scientific sigmoid')
        expected_ic=math.fsum(float(prob[l,j])*float(lw[l])*float(tw[j]) for l in range(33) for j in range(3))
        if abs(score['ic']-expected_ic)>1e-12 or score['top_right']!=float(prob[-1,-1]) or abs(score['naive_average']-prob.double().mean().item())>1e-12 or score['saturated_zero']!=int((prob==0).sum()) or score['saturated_one']!=int((prob==1).sum()):raise ValueError('Scientific aggregation/saturation')
    if len({r['scientific_scores'][n]['top_right'] for n in ['R0','R1','R2','R3']})!=1:raise ValueError('Top-right control')

def audit(out,data,rows,cfg,temperatures,tok):
    from safetensors.torch import load_file
    manifest=json.loads((out/'manifest.json').read_text());ident=manifest['identity'];expected=identity(data)
    for key in ['role','source_sha256','cohort_sha256','data_sha256','temperature_sha256','phi3_library_sha256']:
        if ident[key]!=expected[key]:raise ValueError('Audit source/cohort/temperature lock')
    for rel,digest in ident['source_sha256'].items():
        if sha(ROOT/rel)!=digest or sha(out/'provenance/source'/rel)!=digest:raise ValueError('Source snapshot hash')
    runtime=json.loads((out/'provenance/runtime.json').read_text())
    if runtime['source_identity']!=ident or runtime['working_tree_status'] or runtime['cuda_visible_devices']!='0' or runtime['CPU_threads']!=1 or runtime['run_type']!='Batch' or sha(out/'provenance/modeling_phi3.py')!=ident['phi3_library_sha256']:raise ValueError('Execution/library provenance')
    folder=out/'provenance/readout_context';context=json.loads((folder/'context.json').read_text());fit=json.loads((ROOT/json.loads(PROTOCOL.read_text())['temperature_file']).read_text())
    if sha(folder/'weights.safetensors')!=fit['provenance']['context_weights_sha256'] or context['model_revision']!=cfg['model_revision']:raise ValueError('Shared frozen head/norm context')
    weights=load_file(str(folder/'weights.safetensors'));head=weights['yes_no_head_rows_fp16'];gamma=weights['final_rmsnorm_weight_fp16']
    for row in rows:
        pair=load_record(out,row['question_id'])
        if pair is None:raise ValueError('Incomplete development output')
        r,t=pair;validate_record(row,r,t,cfg,head,gamma,temperatures,w.prompts(tok,row['question'],cfg))
        if tok.decode(r['generated_token_ids'],skip_special_tokens=True).strip()!=r['generated_answer']:raise ValueError('Saved continuation decode mismatch')
    if {p.name for p in (out/'records').iterdir()}!={r['question_id'] for r in rows}:raise ValueError('Extra/missing development record')
    for index,offset in enumerate(range(0,500,25)):verify_chunk(out,index,[r['question_id'] for r in rows[offset:offset+25]])
    return {'status':'DEVELOPMENT500_ARTIFACT_VALIDATION_PASS','records':500,'common_answer_label_state_cache_per_query':True,'variants':['R0','R1','R2','R3'],'temperature_sha256':ident['temperature_sha256'],'test_accessed':False,'note':'Artifact validity only; no held-out confirmation or method selection.'}

def run(args,rows,cfg,temperatures):
    if not args.execute_development_gpu:raise ValueError('Development inference requires separate future approval and explicit execution flag')
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors.torch import load_file
    torch.set_num_threads(1);out=args.out;out.mkdir(parents=True,exist_ok=True);ident=identity(args.data);path=out/'manifest.json'
    if path.exists():
        manifest=json.loads(path.read_text())
        if manifest['identity']!=ident:raise ValueError('Checkpoint identity mismatch')
    else:manifest={'identity':ident,'sessions':[]};write_json(path,manifest)
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    existing=[load_record(out,r['question_id']) for r in rows]
    if all(x is not None for x in existing):
        result=audit(out,args.data,rows,cfg,temperatures,tok);write_json(out/'validation_report.json',result);write_json(out/'execution_status.json',{'status':'DEVELOPMENT_COMPLETE_REVIEW_REQUIRED','records':500,'test_inference':False});return result
    # Verify every previously committed record before any more model inference.
    if any(x is not None for x in existing):
        folder=out/'provenance/readout_context';weights=load_file(str(folder/'weights.safetensors'))
        frozen=json.loads((ROOT/json.loads(PROTOCOL.read_text())['temperature_file']).read_text())
        if sha(folder/'weights.safetensors')!=frozen['provenance']['context_weights_sha256']:raise ValueError('Resume weights')
        for row,pair in zip(rows,existing):
            if pair:validate_record(row,*pair,cfg,weights['yes_no_head_rows_fp16'],weights['final_rmsnorm_weight_fp16'],temperatures,w.prompts(tok,row['question'],cfg))
    if any((out/'staging').glob('*')):raise ValueError('Uncommitted staging requires CPU review; no silent retry')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0):raise ValueError('One visible T4 GPU0 required')
    ref.source_snapshot(out,ident);started=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),torch_dtype=torch.float16,device_map='cuda:0',low_cpu_mem_usage=True,attn_implementation='eager',trust_remote_code=False).eval()
    if model.config.num_hidden_layers!=32 or model.config.hidden_size!=3072 or model.config.rms_norm_eps!=1e-5 or model.lm_head.bias is not None or model.lm_head.weight.dtype!=torch.float16 or model.generation_config.eos_token_id!=cfg['answer_generation']['eos_token_id']:raise ValueError('Pinned model/generation configuration')
    manifest['sessions'].append({'model_allocations':1,'pending':sum(x is None for x in existing),'gpu':torch.cuda.get_device_name(0),'loading_seconds':time.perf_counter()-started});write_json(path,manifest)
    snapshot=ROOT/'.hf-cache/models--microsoft--Phi-3-mini-4k-instruct/snapshots'/cfg['model_revision'];context=export_readout_context(snapshot,out/'provenance/readout_context',cfg['model_revision'])
    fit=json.loads((ROOT/json.loads(PROTOCOL.read_text())['temperature_file']).read_text())
    if context['weights_sha256']!=fit['provenance']['context_weights_sha256']:raise ValueError('Reference/development head-context mismatch')
    weights=load_file(str(out/'provenance/readout_context/weights.safetensors'));head=weights['yes_no_head_rows_fp16'];gamma=weights['final_rmsnorm_weight_fp16']
    if not torch.equal(head,model.lm_head.weight[[3869,1939]].detach().cpu()) or not torch.equal(gamma,model.model.norm.weight.detach().cpu()):raise ValueError('Active model head/norm mismatch')
    write_json(out/'provenance/generation_config.json',model.generation_config.to_dict())
    done={r['question_id'] for r,pair in zip(rows,existing) if pair}
    for index,offset in enumerate(range(0,500,25)):
        for row in rows[offset:offset+25]:
            if row['question_id'] in done:continue
            plan=w.prompts(tok,row['question'],cfg);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter();inputs=tok(plan['answer_prompt'],return_tensors='pt',truncation=False).to(model.device)
            with torch.inference_mode():generated=model.generate(**inputs,**cfg['answer_generation'],pad_token_id=tok.pad_token_id)
            ids=generated[0,inputs.input_ids.shape[1]:].detach().cpu().tolist();answer=tok.decode(ids,skip_special_tokens=True).strip();torch.cuda.synchronize();gen_seconds=time.perf_counter()-start;del inputs,generated
            start=time.perf_counter();original,tensors=w.score(model,tok,plan['assessment_prompt']);torch.cuda.synchronize();assessment_seconds=time.perf_counter()-start
            start=time.perf_counter();scientific,extra=readout_cache(tensors['hidden_selected'],head,gamma,temperatures);cpu_seconds=time.perf_counter()-start;tensors.update(extra)
            stop=bool(ids) and ids[-1] in cfg['answer_generation']['eos_token_id']
            record={**row,**plan,**original,'role':'development_only','generated_answer':answer,'generated_token_ids':ids,'generated_tokens':len(ids),'hit_length_limit':len(ids)==128 and not stop,'stop_reason':'eos' if stop else 'max_new_tokens','evaluation':w.evaluate_answer(answer,row),'correct':w.label_answer(answer,row),'scientific_scores':scientific,'state_sha256':g.tensor_sha(tensors['hidden_selected']),'temperature_sha256':ident['temperature_sha256'],'generation_seconds':gen_seconds,'scoring_seconds':assessment_seconds,'scientific_CPU_seconds':cpu_seconds,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved()}
            validate_record(row,record,tensors,cfg,head,gamma,temperatures,plan);save_record(out,row['question_id'],record,tensors)
        pack_chunk(out,index,[r['question_id'] for r in rows[offset:offset+25]]);write_json(out/'progress.json',{'complete':offset+25,'chunk':index});print('Committed development chunk',index+1,'of20',flush=True)
    result=audit(out,args.data,rows,cfg,temperatures,tok);write_json(out/'validation_report.json',result);write_json(out/'execution_status.json',{'status':'DEVELOPMENT_COMPLETE_REVIEW_REQUIRED','records':500,'test_inference':False});return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['preflight','run','audit']);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--audit-report',type=Path);p.add_argument('--execute-development-gpu',action='store_true');args=p.parse_args();torch.set_num_threads(1)
    lock,rows,temperatures=setup(args.data);cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    if args.action=='run':print(json.dumps(run(args,rows,cfg,temperatures),indent=2));return
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    if args.action=='preflight':
        plans=[w.prompts(tok,r['question'],cfg) for r in rows];write_json(args.out/'preflight.json',{'status':'DEVELOPMENT_TOKENIZER_ONLY_PASS','records':500,'model_loaded':False,'identity':identity(args.data),'temperature_sha256':lock['temperature_sha256'],'assessment_length_range':[min(len(p['assessment_input_ids']) for p in plans),max(len(p['assessment_input_ids']) for p in plans)],'max_answer_input_tokens':max(len(p['answer_input_ids']) for p in plans),'generation_budget':128,'positions':[-3,-2,-1],'test_accessed':False})
    else:
        before={str(p.relative_to(args.out)):sha(p) for p in args.out.rglob('*') if p.is_file()};result=audit(args.out,args.data,rows,cfg,temperatures,tok)
        if before!={str(p.relative_to(args.out)):sha(p) for p in args.out.rglob('*') if p.is_file()}:raise ValueError('Audit mutated raw development data')
        if args.audit_report:
            if args.audit_report.resolve().is_relative_to(args.out.resolve()):raise ValueError('Independent report must be outside raw output')
            write_json(args.audit_report,result)
        print(json.dumps(result,indent=2))
if __name__=='__main__':main()
