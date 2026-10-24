"""Prepared sealed test2000 workflow. No inference/unseal without separate approval."""
import argparse,hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import torch
from capstone.extension_g import development as d,reference as ref,readouts as g
from capstone.extension_g import checkpoints as cp
from capstone.triviaqa_v2 import workflow as w
from capstone.kaggle.support import export_readout_context
from capstone.phase32.test_workflow import sealing as seal
HERE=Path(__file__).resolve().parent

def metadata():
    """Metadata and public-key checks only. Never opens the reserved raw test file."""
    protocol=json.loads((HERE/'protocol_v1.json').read_text());manifest=json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text());lock=json.loads((HERE/'code_analysis_lock_v1.json').read_text())
    if not lock['code_analysis_finalized'] or w.sha(ROOT/'capstone/phase3/cohort_manifest_v1.json')!=protocol['cohort_sha256']:raise ValueError('Cohort/code-analysis lock')
    for rel,sha in lock['source_sha256'].items():
        if w.sha(ROOT/rel)!=sha:raise ValueError('Locked source/analysis changed: '+rel)
    if w.sha(ROOT/protocol['temperature_file'])!=protocol['temperature_sha256'] or w.sha(HERE/'public_key_v1.pem')!=protocol['public_key_sha256']:raise ValueError('Frozen key/temperature')
    expected=[r for r in manifest['assignments'] if r['partition']=='sealed_test']
    if len(expected)!=2000 or len({r['question_id'] for r in expected})!=2000 or manifest['partitions']['sealed_test']['sha256']!=protocol['test_data_sha256']:raise ValueError('Exactly2000 sealed membership')
    return protocol,expected,lock

def read_authorized_rows(data,expected,protocol):
    if w.sha(data)!=protocol['test_data_sha256']:raise ValueError('Exact reserved test export required')
    rows=w.read_jsonl(data)
    if len(rows)!=2000:raise ValueError('Exactly2000 test rows')
    for row,e in zip(rows,expected):
        if set(row)!={'question_id','question','question_sha256','component_id','partition','source_split','canonical_answer','aliases','normalized_aliases'} or any(row[k]!=v for k,v in e.items()) or w.question_key(row['question'])!=row['question_sha256']:raise ValueError('Test source membership/schema')
    return rows

def identity(data):
    ident=ref.identity(data);del ident['no_answers_labels_or_development_test'];ident.update(role='G_SEALED_TEST_ONLY_2000',chunk_size=25,temperature_sha256=w.sha(ROOT/'capstone/phase31/evidence/frozen_temperatures_v1.json'),analysis_lock_sha256=w.sha(HERE/'code_analysis_lock_v1.json'),public_key_sha256=w.sha(HERE/'public_key_v1.pem'),results_sealed=True)
    import importlib.metadata
    ident['cryptography_version']=importlib.metadata.version('cryptography')
    for p in [ROOT/'capstone/extension_g/development.py',ROOT/'capstone/phase31/development_protocol_v1.json',ROOT/'capstone/phase31/evidence/frozen_temperatures_v1.json',*HERE.glob('*.py'),HERE/'protocol_v1.json',HERE/'code_analysis_lock_v1.json',HERE/'public_key_v1.pem']:
        ident['source_sha256'][str(p.relative_to(ROOT))]=w.sha(p)
    return ident

def binding(ident,qid):return {'scope':'G_SEALED_TEST_ONLY_2000','question_id':qid,'run_identity_sha256':seal.digest(seal.canonical(ident)),'analysis_lock_sha256':ident['analysis_lock_sha256']}

def validate_payload(row,record,tensors,cfg,head,gamma,temp,plan=None):
    if row['partition']!='sealed_test' or record['role']!='sealed_test' or record['partition']!='sealed_test':raise ValueError('Test role')
    # Reuse the unchanged, validated development numerical/evaluator validator.
    # Only its hard-coded role assertion is adapted in a transient metadata copy;
    # source row, answer, label, positions, states, logits, scores are unchanged.
    d.validate_record(row,dict(record,role='development_only'),tensors,cfg,head,gamma,temp,plan)

def read_receipt(out,qid,ident):
    base=out/'records'/qid
    if not base.exists():return None
    r=json.loads((base/'receipt.json').read_text());blob=(base/'payload.sealed').read_bytes();info,_,_=seal.header(blob)
    if r!={'question_id':qid,'sealed_sha256':seal.digest(blob),'bytes':len(blob),'binding':binding(ident,qid),'validated_before_sealing':True} or info['binding']!=binding(ident,qid) or info['public_key_sha256']!=ident['public_key_sha256']:raise ValueError('Encrypted checkpoint corruption/binding')
    return r

def commit(out,qid,record,tensors,ident,public_pem):
    if read_receipt(out,qid,ident) is not None:raise ValueError('Never overwrite a sealed query')
    stage=out/'staging'/qid;target=out/'records'/qid
    stage.mkdir(parents=True,exist_ok=False);target.parent.mkdir(parents=True,exist_ok=True)
    blob=seal.seal(seal.payload(record,tensors),public_pem,binding(ident,qid));(stage/'payload.sealed').write_bytes(blob)
    w.write_json(stage/'receipt.json',{'question_id':qid,'sealed_sha256':seal.digest(blob),'bytes':len(blob),'binding':binding(ident,qid),'validated_before_sealing':True});os.replace(stage,target)

def chunk(out,index,ids,ident):
    records={qid:read_receipt(out,qid,ident) for qid in ids}
    if any(r is None for r in records.values()):raise ValueError('Incomplete encrypted chunk')
    target=out/'chunks'/f'chunk-{index:03d}.json';content={'index':index,'records':records}
    if target.exists():
        if json.loads(target.read_text())!=content:raise ValueError('Immutable chunk mismatch')
    else:w.write_json(target,content)

def public_audit(out):
    protocol,expected,lock=metadata();manifest=json.loads((out/'manifest.json').read_text());ident=manifest['identity']
    if ident['role']!='G_SEALED_TEST_ONLY_2000' or ident['data_sha256']!=protocol['test_data_sha256'] or ident['cohort_sha256']!=protocol['cohort_sha256'] or ident['analysis_lock_sha256']!=w.sha(HERE/'code_analysis_lock_v1.json') or ident['public_key_sha256']!=protocol['public_key_sha256'] or ident['temperature_sha256']!=protocol['temperature_sha256']:raise ValueError('Sealed run lock')
    expected_identity=identity(HERE/'protocol_v1.json')
    if ident['source_sha256']!=expected_identity['source_sha256'] or ident['phi3_library_sha256']!=expected_identity['phi3_library_sha256'] or ident['cryptography_version']!='50.0.2':raise ValueError('Source/library/crypto lock')
    baseline=json.loads((ROOT/'capstone/phase3/protocol_v1.json').read_text())
    if ident['versions']!=baseline['baseline_runtime']:raise ValueError('Pinned runtime versions')
    runtime=json.loads((out/'provenance/runtime.json').read_text())
    if runtime['source_identity']!=ident or runtime['working_tree_status'] or runtime['cuda_visible_devices']!='0' or runtime['CPU_threads']!=1 or runtime['run_type']!='Batch' or w.sha(out/'provenance/modeling_phi3.py')!=ident['phi3_library_sha256']:raise ValueError('Saved batch/runtime provenance')
    for rel,sha in ident['source_sha256'].items():
        if w.sha(ROOT/rel)!=sha or w.sha(out/'provenance/source'/rel)!=sha:raise ValueError('Sealed source provenance')
    ids=[r['question_id'] for r in expected]
    if {p.name for p in (out/'records').iterdir()}!=set(ids):raise ValueError('Incomplete/extra sealed queries')
    for qid in ids:read_receipt(out,qid,ident)
    if len(list((out/'chunks').glob('*.json')))!=80:raise ValueError('Expected80 chunks')
    for index,start in enumerate(range(0,2000,25)):
        saved=json.loads((out/'chunks'/f'chunk-{index:03d}.json').read_text());expected_chunk={'index':index,'records':{qid:read_receipt(out,qid,ident) for qid in ids[start:start+25]}}
        if saved!=expected_chunk:raise ValueError('Sealed chunk mismatch')
    return {'status':'SEALED_TEST2000_PUBLIC_INTEGRITY_PASS_PENDING_AUTHORIZED_UNSEAL','records':2000,'chunks':80,'outcomes_decrypted':False,'scientific_independent_validation':'Deferred until explicitly authorized unseal; public hashes cannot re-audit encrypted scientific contents'}

def run(args):
    if not args.execute_test_gpu:raise ValueError('Separate test GPU authorization required; no test data opened')
    protocol,expected,lock=metadata();rows=read_authorized_rows(args.data,expected,protocol)
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors.torch import load_file
    torch.set_num_threads(1);cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json');out=args.out;out.mkdir(parents=True,exist_ok=True);ident=identity(args.data);path=out/'manifest.json'
    if path.exists():
        manifest=json.loads(path.read_text())
        if manifest['identity']!=ident:raise ValueError('Resume identity mismatch')
    else:manifest={'identity':ident,'sessions':[]};w.write_json(path,manifest)
    done={r['question_id'] for r in rows if read_receipt(out,r['question_id'],ident) is not None}
    if len(done)==2000:
        result=public_audit(out);w.write_json(out/'sealed_capture_report.json',result);return result
    if any((out/'staging').glob('*')):raise ValueError('Uncommitted sealed staging needs review')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0):raise ValueError('Exactly one visible T4 GPU0')
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    # Token-plan checks run only inside separately authorized test execution.
    for row in rows:w.prompts(tok,row['question'],cfg)
    ref.source_snapshot(out,ident);start=time.perf_counter();model=AutoModelForCausalLM.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),torch_dtype=torch.float16,device_map='cuda:0',low_cpu_mem_usage=True,attn_implementation='eager',trust_remote_code=False).eval()
    if model.config.num_hidden_layers!=32 or model.config.hidden_size!=3072 or model.config.rms_norm_eps!=1e-5 or model.lm_head.bias is not None or model.lm_head.weight.dtype!=torch.float16 or model.generation_config.eos_token_id!=cfg['answer_generation']['eos_token_id']:raise ValueError('Pinned model/generation configuration')
    manifest['sessions'].append({'pending':2000-len(done),'model_allocations':1,'gpu':torch.cuda.get_device_name(0),'loading_seconds':time.perf_counter()-start});w.write_json(path,manifest)
    snapshot=ROOT/'.hf-cache/models--microsoft--Phi-3-mini-4k-instruct/snapshots'/cfg['model_revision'];context=export_readout_context(snapshot,out/'provenance/readout_context',cfg['model_revision']);fit=json.loads((ROOT/protocol['temperature_file']).read_text())
    if context['weights_sha256']!=fit['provenance']['context_weights_sha256']:raise ValueError('Frozen head/norm context')
    weights=load_file(str(out/'provenance/readout_context/weights.safetensors'));head=weights['yes_no_head_rows_fp16'];gamma=weights['final_rmsnorm_weight_fp16'];temp=torch.tensor(fit['temperatures_applied_float32'],dtype=torch.float32);public=(HERE/'public_key_v1.pem').read_bytes()
    if not torch.equal(head,model.lm_head.weight[[3869,1939]].detach().cpu()) or not torch.equal(gamma,model.model.norm.weight.detach().cpu()):raise ValueError('Active model head/norm mismatch')
    w.write_json(out/'provenance/generation_config.json',model.generation_config.to_dict())
    for index,start in enumerate(range(0,2000,25)):
        for row in rows[start:start+25]:
            if row['question_id'] in done:continue
            plan=w.prompts(tok,row['question'],cfg);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter();inputs=tok(plan['answer_prompt'],return_tensors='pt',truncation=False).to(model.device)
            with torch.inference_mode():generated=model.generate(**inputs,**cfg['answer_generation'],pad_token_id=tok.pad_token_id)
            ids=generated[0,inputs.input_ids.shape[1]:].detach().cpu().tolist();answer=tok.decode(ids,skip_special_tokens=True).strip();torch.cuda.synchronize();generation_seconds=time.perf_counter()-t0;del inputs,generated
            t0=time.perf_counter();original,tensors=w.score(model,tok,plan['assessment_prompt']);torch.cuda.synchronize();scoring_seconds=time.perf_counter()-t0;t0=time.perf_counter();science,extra=d.readout_cache(tensors['hidden_selected'],head,gamma,temp);cpu_seconds=time.perf_counter()-t0;tensors.update(extra);stop=bool(ids) and ids[-1] in cfg['answer_generation']['eos_token_id']
            record={**row,**plan,**original,'role':'sealed_test','generated_answer':answer,'generated_token_ids':ids,'generated_tokens':len(ids),'hit_length_limit':len(ids)==128 and not stop,'stop_reason':'eos' if stop else 'max_new_tokens','evaluation':w.evaluate_answer(answer,row),'correct':w.label_answer(answer,row),'scientific_scores':science,'state_sha256':g.tensor_sha(tensors['hidden_selected']),'temperature_sha256':protocol['temperature_sha256'],'generation_seconds':generation_seconds,'scoring_seconds':scoring_seconds,'scientific_CPU_seconds':cpu_seconds,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved()}
            validate_payload(row,record,tensors,cfg,head,gamma,temp,plan)
            if tok.decode(ids,skip_special_tokens=True).strip()!=answer:raise ValueError('Answer token decode')
            commit(out,row['question_id'],record,tensors,ident,public)
        chunk(out,index,[r['question_id'] for r in rows[start:start+25]],ident);w.write_json(out/'progress.json',{'committed':start+25,'chunks':index+1,'sealed':True});print('Committed sealed test chunk',index+1,'of80',flush=True)
    result=public_audit(out);w.write_json(out/'sealed_capture_report.json',result);return result

def unseal_results(args):
    if not args.authorize_unseal_results:raise ValueError('Separate unseal authorization required; no ciphertext/private key opened')
    protocol,expected,lock=metadata();public_audit(args.out)
    if args.unsealed_out.exists():raise ValueError('Never merge/overwrite unsealed results')
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json');tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    context=args.out/'provenance/readout_context';fit=json.loads((ROOT/protocol['temperature_file']).read_text())
    if w.sha(context/'weights.safetensors')!=fit['provenance']['context_weights_sha256']:raise ValueError('Unseal context')
    weights=load_file(str(context/'weights.safetensors'));head=weights['yes_no_head_rows_fp16'];gamma=weights['final_rmsnorm_weight_fp16'];temp=torch.tensor(fit['temperatures_applied_float32']);ident=json.loads((args.out/'manifest.json').read_text())['identity'];private=args.private_key.read_bytes();args.unsealed_out.mkdir(parents=True,mode=0o700)
    for e in expected:
        qid=e['question_id'];record,tensors=seal.unpack(seal.unseal((args.out/'records'/qid/'payload.sealed').read_bytes(),private,binding(ident,qid)))
        row={k:record[k] for k in ['question_id','question','question_sha256','component_id','partition','source_split','canonical_answer','aliases','normalized_aliases']}
        if any(row[k]!=v for k,v in e.items()) or w.question_key(row['question'])!=e['question_sha256']:raise ValueError('Unsealed membership')
        validate_payload(row,record,tensors,cfg,head,gamma,temp,w.prompts(tok,row['question'],cfg))
        if tok.decode(record['generated_token_ids'],skip_special_tokens=True).strip()!=record['generated_answer']:raise ValueError('Unsealed token decode')
        cp.save_record(args.unsealed_out,qid,record,tensors)
    w.write_json(args.unsealed_out/'validated_unseal_receipt.json',{'status':'AUTHORIZED_TEST2000_UNSEAL_SCIENTIFIC_VALIDATION_PASS','records':2000,'analysis_lock_sha256':ident['analysis_lock_sha256'],'identity':ident})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['metadata-preflight','run','public-audit','unseal']);p.add_argument('--data',type=Path);p.add_argument('--out',type=Path);p.add_argument('--execute-test-gpu',action='store_true');p.add_argument('--authorize-unseal-results',action='store_true');p.add_argument('--private-key',type=Path);p.add_argument('--unsealed-out',type=Path);args=p.parse_args();torch.set_num_threads(1)
    if args.action=='metadata-preflight':
        protocol,expected,lock=metadata();print(json.dumps({'status':'SEALED_TEST_METADATA_ONLY_PREFLIGHT_PASS','queries':len(expected),'test_text_or_gold_opened':False,'model_loaded':False,'GPU_execution_authorized':False,'unseal_authorized':False}))
    elif args.action=='run':print(json.dumps(run(args),indent=2))
    elif args.action=='public-audit':print(json.dumps(public_audit(args.out),indent=2))
    else:unseal_results(args)
if __name__=='__main__':main()
