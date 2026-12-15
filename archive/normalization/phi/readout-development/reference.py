"""Prepared 500-reference assessment-only workflow. No answers, labels or dev/test input."""
import argparse,hashlib,importlib.metadata,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from capstone.triviaqa_v2 import workflow as w
from capstone.extension_g import readouts as g
from capstone.extension_g.checkpoints import load_record,save_record,pack_chunk,restore,verify_chunk
from capstone.kaggle.support import export_readout_context,sha,write_json

def load_rows(data):
    manifest=json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text())
    if sha(data)!=manifest['partitions']['reference']['sha256']:raise ValueError('Locked reference input hash')
    rows=w.read_jsonl(data);expected=[x for x in manifest['assignments'] if x['partition']=='reference']
    if len(rows)!=500 or len({r['question_id'] for r in rows})!=500:raise ValueError('Exactly500 reference queries')
    for r,e in zip(rows,expected):
        if set(r)!={'question_id','question_sha256','component_id','partition','source_split','question'}:raise ValueError('Reference input contains labels/aliases or extra fields')
        if any(r[k]!=v for k,v in e.items()) or w.question_key(r['question'])!=r['question_sha256']:raise ValueError('Reference membership/partition')
    return rows

def identity(data):
    paths=[Path(__file__),ROOT/'capstone/extension_g/readouts.py',ROOT/'capstone/extension_g/checkpoints.py',ROOT/'capstone/phase3/protocol_v1.json',ROOT/'capstone/phase3/cohort_manifest_v1.json',ROOT/'capstone/triviaqa_v2/workflow.py',ROOT/'capstone/triviaqa_v2/evaluation.py',ROOT/'capstone/triviaqa_v2/protocol.json',ROOT/'capstone/triviaqa/workflow.py',ROOT/'capstone/kaggle/support.py',ROOT/'ql_uncertainty/internal_confidence.py',ROOT/'ql_uncertainty/prompt.py',ROOT/'ql_uncertainty/utils.py']
    return {'role':'G_REFERENCE_ONLY_500','cohort_sha256':sha(ROOT/'capstone/phase3/cohort_manifest_v1.json'),'data_sha256':sha(data),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},'versions':{n:importlib.metadata.version(n) for n in ['torch','transformers','numpy','tokenizers','accelerate','huggingface-hub']},'python':sys.version,'scientific_backend':'CPU torch float32 one thread; active FP16 head upcast; float64 scale reduction','original_backend':'one T4 FP16 eager','chunk_size':25,'no_answers_labels_or_development_test':True,'phi3_library_sha256':sha(Path(importlib.metadata.distribution('transformers').locate_file('transformers/models/phi3/modeling_phi3.py')))}

def token_plan(tok,row,cfg):
    # Reuse BOTH original frozen prompt construction/context checks, then retain
    # only assessment fields. No model answer or reference target is involved.
    return {k:v for k,v in w.prompts(tok,row['question'],cfg).items() if not k.startswith('answer_')}

def validate(row,record,tensors,cfg,plan=None):
    import torch
    if any(record.get(k)!=v for k,v in row.items()) or record.get('role')!='reference_unlabeled':raise ValueError('Reference source row')
    forbidden={'generated_answer','evaluation','correct','canonical_answer','aliases','normalized_aliases','label'}
    if forbidden&set(record):raise ValueError('Forbidden answer/label')
    if plan and any(record.get(k)!=v for k,v in plan.items()):raise ValueError('Prompt/token positions changed')
    if record['selected_relative_positions']!=[-3,-2,-1]:raise ValueError('Selection')
    if tensors['hidden_selected'].dtype!=torch.float16 or tensors['yes_no_logits_selected'].dtype!=torch.float16:raise ValueError('Original precision')
    w.validate_record(record,tensors,1e-5)
    logits=tensors['scientific_R0_logits'];m=tensors['scientific_R0_margins']
    if logits.shape!=(33,3,2) or logits.dtype!=torch.float32 or not torch.equal(m,logits[:,:,0]-logits[:,:,1]) or not torch.isfinite(m).all():raise ValueError('Scientific raw margins')
    if record['state_sha256']!=g.tensor_sha(tensors['hidden_selected']) or record['raw_margin_sha256']!=g.tensor_sha(m):raise ValueError('Cache tensor provenance')

def source_snapshot(out,ident):
    paths=ident['source_sha256']
    for rel,digest in paths.items():
        p=ROOT/rel;assert sha(p)==digest
        dest=out/'provenance/source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    library=Path(importlib.metadata.distribution('transformers').locate_file('transformers/models/phi3/modeling_phi3.py'))
    dest=out/'provenance/modeling_phi3.py';shutil.copyfile(library,dest)
    if sha(dest)!=ident['phi3_library_sha256']:raise ValueError('Phi implementation provenance')
    import torch
    write_json(out/'provenance/runtime.json',{'torch_build':torch.__config__.show(),'CPU_threads':torch.get_num_threads(),'source_identity':ident,'git_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'working_tree_status':subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'run_type':os.environ.get('KAGGLE_KERNEL_RUN_TYPE')})

def audit(out,rows,cfg,tok,data,freeze=False):
    import torch,numpy as np
    from safetensors.torch import load_file
    ident=json.loads((out/'manifest.json').read_text())['identity']
    if ident['cohort_sha256']!=sha(ROOT/'capstone/phase3/cohort_manifest_v1.json') or ident['data_sha256']!=json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text())['partitions']['reference']['sha256']:raise ValueError('Audit cohort/data identity')
    for rel,digest in ident['source_sha256'].items():
        if sha(ROOT/rel)!=digest or sha(out/'provenance/source'/rel)!=digest:raise ValueError('Audit source identity')
    expected=identity(data)
    for key in ['role','cohort_sha256','data_sha256','source_sha256','scientific_backend','original_backend','chunk_size','no_answers_labels_or_development_test','phi3_library_sha256']:
        if ident[key]!=expected[key]:raise ValueError('Audit locked source identity')
    if sha(out/'provenance/modeling_phi3.py')!=ident['phi3_library_sha256']:raise ValueError('Saved Phi source identity')
    runtime=json.loads((out/'provenance/runtime.json').read_text())
    if runtime['working_tree_status'] or runtime['cuda_visible_devices']!='0' or runtime['CPU_threads']!=1:raise ValueError('Saved execution environment')
    context=json.loads((out/'provenance/readout_context/context.json').read_text());folder=out/'provenance/readout_context'
    if context['weights_sha256']!='80b97dc624bd07c21ab0f5d8497078442a028f86b76ca228f4681d75e6456401' or sha(folder/'weights.safetensors')!=context['weights_sha256'] or context['model_revision']!=cfg['model_revision'] or context['yes_no_token_ids']!=[3869,1939]:raise ValueError('Context provenance')
    head=load_file(str(folder/'weights.safetensors'))['yes_no_head_rows_fp16']
    records=[];margins=[];max_projection=0.;max_ic=0.
    for row in rows:
        pair=load_record(out,row['question_id'])
        if pair is None:raise ValueError('Incomplete reference output')
        r,t=pair;validate(row,r,t,cfg,token_plan(tok,row,cfg))
        if r['context_weights_sha256']!=context['weights_sha256']:raise ValueError('Per-query head-context mismatch')
        exact=t['hidden_selected'].squeeze(1).double()@head.double().T
        if not torch.allclose(t['scientific_R0_logits'].double(),exact,rtol=2e-5,atol=2e-4):raise ValueError('Scientific raw projection independent FP64 reference')
        max_projection=max(max_projection,(t['scientific_R0_logits'].double()-exact).abs().max().item());max_ic=max(max_ic,abs(r['ic']-r['reconstructed_ic']))
        records.append(r);margins.append(t['scientific_R0_margins'])
    if len(list((out/'records').iterdir()))!=500:raise ValueError('Extra/missing reference records')
    for i,offset in enumerate(range(0,500,25)):verify_chunk(out,i,[r['question_id'] for r in rows[offset:offset+25]])
    tensor=torch.stack(margins);ids=[r['question_id'] for r in rows]
    provenance={'partition':'reference','cohort_manifest_sha256':ident['cohort_sha256'],'context_weights_sha256':context['weights_sha256'],'source_identity_sha256':hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()}
    fit=g.fit_reference_temperatures(tensor,ids,ids,provenance)
    independent=tensor.numpy().astype(np.float64);scale=np.sqrt(np.mean(independent**2,axis=(0,2)));temperatures=np.maximum(scale,1e-6)/max(scale[-1],1e-6);temperatures[-1]=1
    if not np.allclose(temperatures,fit['temperatures_float64'],rtol=1e-12,atol=1e-12):raise ValueError('Independent reference temperature reduction')
    checks={r['question_id']:r['tensor_sha256'] for r in records};fit['record_tensor_sha256']=checks
    target=out/'frozen_temperatures_v1.json'
    if target.exists():
        saved=json.loads(target.read_text())
        for key in ['version','kind','provenance','query_ids','raw_margin_tensor_sha256','temperatures_applied_float32','labels_used','record_tensor_sha256']:
            if saved[key]!=fit[key]:raise ValueError('Frozen reference temperature provenance/value mismatch')
        for key in ['reference_scale_float64','temperatures_float64']:
            if not np.allclose(saved[key],fit[key],rtol=1e-12,atol=1e-12):raise ValueError('Frozen reference reduction mismatch')
    elif freeze:write_json(target,fit)
    else:raise ValueError('Missing frozen temperature output; independent audit never creates it')
    result={'status':'REFERENCE_500_CPU_AUDIT_PASS','records':500,'answers_generated':0,'correctness_labels_used':0,'max_FP32_projection_abs_error_vs_FP64':max_projection,'max_original_IC_reconstruction_error':max_ic,'assessment_seconds':sum(r['assessment_seconds'] for r in records),'scientific_raw_CPU_seconds':sum(r['scientific_raw_CPU_seconds'] for r in records),'peak_allocated_gib':max(r['peak_cuda_allocated_bytes'] for r in records)/2**30,'peak_reserved_gib':max(r['peak_cuda_reserved_bytes'] for r in records)/2**30,'temperature_sha256':sha(target),'timing_note':'Per-query synchronized assessment plus separate CPU raw readout; excludes model loading, source downloads and checkpoint I/O.'}
    if freeze:write_json(out/'validation_report.json',result)
    return result

def run(args,rows,cfg):
    if not args.execute_reference_gpu:raise ValueError('GPU execution not authorized by preparation; explicit flag required only after new approval')
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors.torch import load_file
    torch.set_num_threads(1);out=args.out;out.mkdir(parents=True,exist_ok=True);ident=identity(args.data)
    path=out/'manifest.json'
    if path.exists():
        manifest=json.loads(path.read_text())
        if manifest['identity']!=ident:raise ValueError('Resume source/config/cohort/runtime mismatch')
    else:manifest={'identity':ident,'sessions':[]};write_json(path,manifest)
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    pending=[]
    for row in rows:
        pair=load_record(out,row['question_id'])
        if pair is None:pending.append(row)
        else:validate(row,*pair,cfg,token_plan(tok,row,cfg))
    # Completed checkpoint must never allocate a pretrained model.
    if not pending:
        report=audit(out,rows,cfg,tok,args.data,freeze=True)
        write_json(out/'execution_status.json',{'status':'REFERENCE_EXTRACTION_COMPLETE_REVIEW_REQUIRED','records':500,'model_answers':0,'correctness_labels':0})
        return report
    if any((out/'staging').glob('*')):raise ValueError('Interrupted staged query; review before more inference')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0):raise ValueError('Expose only T4 GPU0')
    source_snapshot(out,ident);start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),torch_dtype=torch.float16,device_map='cuda:0',low_cpu_mem_usage=True,attn_implementation='eager',trust_remote_code=False).eval()
    if model.config.num_hidden_layers!=32 or model.config.hidden_size!=3072 or model.config.rms_norm_eps!=1e-5 or model.lm_head.bias is not None or model.lm_head.weight.dtype!=torch.float16:raise ValueError('Pinned architecture/precision')
    manifest['sessions'].append({'pending':len(pending),'model_allocations':1,'loading_seconds':time.perf_counter()-start,'gpu':torch.cuda.get_device_name(0)});write_json(path,manifest)
    snapshot=ROOT/'.hf-cache/models--microsoft--Phi-3-mini-4k-instruct/snapshots'/cfg['model_revision']
    context=export_readout_context(snapshot,out/'provenance/readout_context',cfg['model_revision']);head=load_file(str(out/'provenance/readout_context/weights.safetensors'))['yes_no_head_rows_fp16']
    if not torch.equal(head,model.lm_head.weight[[3869,1939]].detach().cpu()):raise ValueError('Actual active head differs from cached context')
    pendingids={r['question_id'] for r in pending};started=time.perf_counter()
    for index,offset in enumerate(range(0,500,25)):
        chunk=rows[offset:offset+25]
        for row in chunk:
            if row['question_id'] not in pendingids:continue
            plan=token_plan(tok,row,cfg);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter()
            scores,tensors=w.score(model,tok,plan['assessment_prompt']);torch.cuda.synchronize();seconds=time.perf_counter()-t0
            t0=time.perf_counter();logits=g.raw_logits(tensors['hidden_selected'],head);m=logits[:,:,0]-logits[:,:,1];cpu_seconds=time.perf_counter()-t0
            tensors.update(scientific_R0_logits=logits,scientific_R0_margins=m)
            r={**row,**plan,**scores,'role':'reference_unlabeled','state_sha256':g.tensor_sha(tensors['hidden_selected']),'raw_margin_sha256':g.tensor_sha(m),'assessment_seconds':seconds,'scientific_raw_CPU_seconds':cpu_seconds,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),'context_weights_sha256':context['weights_sha256']}
            validate(row,r,tensors,cfg,plan);save_record(out,row['question_id'],r,tensors)
        pack_chunk(out,index,[r['question_id'] for r in chunk]);write_json(out/'progress.json',{'complete':min(offset+25,500),'elapsed_processing_seconds':time.perf_counter()-started,'chunk_index':index});print('Committed reference chunk',index+1,'of20',flush=True)
    report=audit(out,rows,cfg,tok,args.data,freeze=True);write_json(out/'execution_status.json',{'status':'REFERENCE_EXTRACTION_COMPLETE_REVIEW_REQUIRED','records':500,'model_answers':0,'correctness_labels':0});return report

def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['preflight','run','audit']);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--restore-from',type=Path);p.add_argument('--audit-report',type=Path);p.add_argument('--execute-reference-gpu',action='store_true');args=p.parse_args()
    if args.restore_from:restore(args.restore_from,args.out)
    torch.set_num_threads(1);rows=load_rows(args.data);cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    protocol=json.loads((ROOT/'capstone/phase3/protocol_v1.json').read_text())
    if protocol['cohort_manifest_sha256']!=sha(ROOT/'capstone/phase3/cohort_manifest_v1.json') or protocol['baseline_protocol_sha256']!=sha(ROOT/'capstone/triviaqa_v2/protocol.json'):raise ValueError('Protocol lock changed')
    if args.action=='run':print(json.dumps(run(args,rows,cfg),indent=2));return
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    if args.action=='preflight':
        plans=[token_plan(tok,r,cfg) for r in rows];write_json(args.out/'preflight.json',{'status':'REFERENCE_ONLY_TOKENIZER_PASS','identity':identity(args.data),'n':500,'model_loaded':False,'assessment_length_min':min(len(x['assessment_input_ids']) for x in plans),'assessment_length_max':max(len(x['assessment_input_ids']) for x in plans),'three_positions_verified':True,'no_gold_reference_fields':True})
    else:
        before={str(p.relative_to(args.out)):sha(p) for p in args.out.rglob('*') if p.is_file()}
        report=audit(args.out,rows,cfg,tok,args.data)
        if before!={str(p.relative_to(args.out)):sha(p) for p in args.out.rglob('*') if p.is_file()}:raise ValueError('Independent audit mutated raw outputs')
        if args.audit_report:
            if args.audit_report.resolve().is_relative_to(args.out.resolve()):raise ValueError('Independent audit report must be outside raw output')
            write_json(args.audit_report,report)
        print(json.dumps(report,indent=2))
if __name__=='__main__':main()
