"""Qwen development100 / future encrypted test2000. Explicit GPU opt-in only."""
import argparse
import importlib.metadata
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from capstone.phase4b import adapter as a
from capstone.extension_g import checkpoints as cp
from capstone.phase32.test_workflow import sealing as seal
from capstone.triviaqa_v2.evaluation import evaluate_answer,evaluator_identity


def immutable_json(path,value):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError('Immutable provenance mismatch: '+path.name)
    else:a.write_json(path,value)


def metadata(partition):
    cfg=a.config(); lock=json.loads((a.HERE/'analysis_lock_v1.json').read_text())
    manifest=json.loads((a.HERE/'cohort_manifest_v1.json').read_text())
    for rel,expected in lock['source_sha256'].items():
        if a.sha(ROOT/rel)!=expected: raise ValueError('Locked source changed: '+rel)
    if a.sha(a.HERE/'cohort_manifest_v1.json')!=lock['cohort_sha256']: raise ValueError('Cohort lock')
    if evaluator_identity()['source_sha256']!=cfg['evaluation']['installed_package_source_sha256'] or evaluator_identity()['rouge_score_version']!='0.1.2': raise ValueError('Evaluator package changed')
    from transformers.models.qwen2 import modeling_qwen2
    if a.sha(Path(inspect.getsourcefile(modeling_qwen2)))!=lock['modeling_qwen2_sha256']: raise ValueError('Qwen implementation changed')
    expected=[r for r in manifest['assignments'] if r['partition']==partition]
    if len(expected)!=(100 if partition=='development' else 2000): raise ValueError('Partition size')
    return cfg,lock,manifest,expected


def rows_for(data,partition):
    cfg,lock,manifest,expected=metadata(partition)
    if a.sha(data)!=manifest['partitions'][partition]['sha256']: raise ValueError('Wrong private partition input')
    rows=a.read_jsonl(data)
    if len(rows)!=len(expected): raise ValueError('Partition row count')
    from capstone.triviaqa_v2.workflow import question_key
    for r,e in zip(rows,expected):
        if set(r)!=set(e)|{'question','canonical_answer','aliases','normalized_aliases'} or any(r[k]!=v for k,v in e.items()) or question_key(r['question'])!=e['question_sha256']: raise ValueError('Membership/schema/hash')
    return cfg,lock,rows


def identity(data,partition):
    _,lock,_,_=metadata(partition)
    return dict(scope='QWEN_R0R2_v1',partition=partition,data_sha256=a.sha(data),
        cohort_sha256=lock['cohort_sha256'],analysis_lock_sha256=a.sha(a.HERE/'analysis_lock_v1.json'),
        public_key_sha256=lock['public_key_sha256'],source_sha256=lock['source_sha256'],
        model_revision=a.config()['model']['model_revision'])


def verify_plan(tok,row):
    plan=a.prompts(tok,row['question'])
    if a.plan_hash(plan)!=row['plan_sha256'] or plan['selected_positions']!=row['selected_positions'] or plan['selected_token_ids']!=row['selected_token_ids']: raise ValueError('Frozen token plan')
    return plan


def validate_record(row,r,t,head,gamma,tok):
    plan=verify_plan(tok,row)
    if any(r.get(k)!=v for k,v in row.items()) or r.get('plan')!=plan: raise ValueError('Record source/plan identity')
    ids=r['generated_token_ids']; eos=[151645,151643]
    stop=bool(ids) and ids[-1] in eos
    if not 1<=len(ids)<=128 or any(not 0<=i<151936 for i in ids) or any(i in eos for i in ids[:-1]): raise ValueError('Continuation tokens')
    answer=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
    if r['generated_answer']!=answer or r['generated_tokens']!=len(ids) or r['stop_reason']!=('eos' if stop else 'max_new_tokens') or r['hit_length_limit']!=(len(ids)==128 and not stop) or (not stop and len(ids)!=128): raise ValueError('Full-answer/stop contract')
    evaluation=evaluate_answer(answer,row)
    if r['evaluation']!=evaluation or r['correct']!=evaluation['primary_rouge_correct']: raise ValueError('Evaluator labels')
    if r['state_sha256']!=a.tensor_sha(t['hidden_selected']) or r['head_sha256']!=a.tensor_sha(head) or r['gamma_sha256']!=a.tensor_sha(gamma): raise ValueError('Cache/context hashes')
    a.validate_science(t['hidden_selected'],head,gamma,r['scientific_scores'],t)
    for key in ['native_logits_fp16','native_p_yes_fp16','final_pre_norm_selected','final_native_normalized_selected']:
        if t[key].dtype!=torch.float16 or not torch.isfinite(t[key]).all(): raise ValueError('Native FP16 cache')
    if t['native_logits_fp16'].shape!=(37,6,2) or t['native_p_yes_fp16'].shape!=(37,6): raise ValueError('Native dimensions')
    if t['final_pre_norm_selected'].shape!=(1,6,2048) or not torch.equal(t['hidden_selected'][-1],t['final_native_normalized_selected']): raise ValueError('Final normalization hook identity')
    if (torch.softmax(t['native_logits_fp16'],dim=-1)[...,0].double()-t['native_p_yes_fp16']).abs().max()>.001: raise ValueError('Native probability replay')
    if any(abs(r['native_scores'][k]-v)>1e-12 for k,v in a.summarize(t['native_p_yes_fp16']).items()): raise ValueError('Native aggregation')
    h=t['hidden_selected'].squeeze(1).double()
    for key,expected in [('state_mean_square',h.square().mean(-1)),('state_rms_with_epsilon',(h.square().mean(-1)+a.EPS).sqrt())]:
        if not torch.allclose(t[key].double(),expected,atol=1e-7,rtol=1e-6): raise ValueError('RMS provenance')


def binding(ident,qid): return dict(scope='QWEN_TEST2000_v1',question_id=qid,identity_sha256=a.digest(ident),analysis_lock_sha256=ident['analysis_lock_sha256'])


def sealed_receipt(out,qid,ident):
    folder=out/'records'/qid
    if not folder.exists(): return None
    receipt=json.loads((folder/'receipt.json').read_text()); blob=(folder/'payload.sealed').read_bytes(); header,_,_=seal.header(blob)
    if receipt!=dict(question_id=qid,binding=binding(ident,qid),sha256=seal.digest(blob),bytes=len(blob),validated_before_sealing=True) or header['binding']!=binding(ident,qid) or header['public_key_sha256']!=ident['public_key_sha256']: raise ValueError('Sealed receipt/binding')
    if set(p.name for p in folder.iterdir())!={'receipt.json','payload.sealed'}: raise ValueError('Plaintext/extra test member')
    return receipt


def commit_sealed(out,qid,record,tensors,ident):
    if sealed_receipt(out,qid,ident) is not None: raise ValueError('Never overwrite test query')
    stage=out/'staging'/qid;stage.mkdir(parents=True,exist_ok=False)
    blob=seal.seal(seal.payload(record,tensors),(a.HERE/'public_key_v1.pem').read_bytes(),binding(ident,qid))
    (stage/'payload.sealed').write_bytes(blob)
    a.write_json(stage/'receipt.json',dict(question_id=qid,binding=binding(ident,qid),sha256=seal.digest(blob),bytes=len(blob),validated_before_sealing=True))
    (out/'records').mkdir(exist_ok=True);stage.replace(out/'records'/qid)


def check_chunk(out,index,ids,ident,write=False):
    if ident['partition']=='development':
        if write:return cp.pack_chunk(out,index,ids)
        return cp.verify_chunk(out,index,ids)
    content=dict(index=index,records={q:sealed_receipt(out,q,ident) for q in ids})
    if any(x is None for x in content['records'].values()): raise ValueError('Missing sealed query')
    path=out/'chunks'/f'chunk-{index:03d}.json'
    if write and not path.exists(): a.write_json(path,content)
    if json.loads(path.read_text())!=content: raise ValueError('Immutable sealed chunk')
    return content


def resource_gate(records,loading_seconds):
    peak=max(r['peak_cuda_reserved_bytes'] for r in records)/2**30
    # Conservative fixed 20% allowance over mean measured complete query computation.
    projection=loading_seconds+1.2*2000*sum(r['query_seconds'] for r in records)/len(records)
    return dict(pass_gate=peak<13 and projection<=14400,records=len(records),
        peak_reserved_gib=peak,projected_test_wall_seconds=projection,
        formula='loading_seconds + 1.2 * 2000 * mean(query_seconds)',gpu_gate_only_not_AUROC=True)


def audit(out,data,partition):
    cfg,lock,rows=rows_for(data,partition);ident=identity(data,partition)
    manifest=json.loads((out/'manifest.json').read_text())
    if manifest['identity']!=ident: raise ValueError('Run identity')
    runtime=json.loads((out/'provenance/runtime.json').read_text())
    if runtime['identity']!=ident or runtime['run_type']!='Batch' or runtime['cuda_visible_devices']!='0' or runtime['working_tree_status'] or runtime['CPU_threads']!=1: raise ValueError('Native batch provenance')
    if runtime['versions']!=dict(cfg['runtime'],cryptography='50.0.2') or runtime['python']!='3.11.13': raise ValueError('Pinned runtime versions')
    for rel,digest in lock['source_sha256'].items():
        if a.sha(out/'provenance/source'/rel)!=digest: raise ValueError('Source snapshot')
    if a.sha(out/'provenance/modeling_qwen2.py')!=lock['modeling_qwen2_sha256']: raise ValueError('Native implementation snapshot')
    if json.loads((out/'provenance/generation_effective.json').read_text())!=a.generation().to_dict(): raise ValueError('Effective decoding identity')
    ids=[r['question_id'] for r in rows]
    if {p.name for p in (out/'records').iterdir()}!=set(ids): raise ValueError('Incomplete/extra capture')
    context=json.loads((out/'provenance/context.json').read_text())
    if context['model_revision']!=ident['model_revision'] or a.sha(out/'provenance/context.safetensors')!=context['safetensors_sha256']: raise ValueError('Active context identity')
    if partition=='development':
        from safetensors.torch import load_file
        tensors=load_file(str(out/'provenance/context.safetensors'));head,gamma=tensors['head'],tensors['gamma']
        if context['head_sha256']!=a.tensor_sha(head) or context['gamma_sha256']!=a.tensor_sha(gamma):raise ValueError('Head/gamma content identity')
        tok=a.tokenizer(out/'provenance/model_metadata'); records=[]
        for row in rows:
            r,t=cp.load_record(out,row['question_id']);validate_record(row,r,t,head,gamma,tok);records.append(r)
        gate=resource_gate(records,sum(s['loading_seconds'] for s in manifest['sessions']))
        if not gate['pass_gate']: raise ValueError('Measured resource gate failed')
    else:
        for q in ids:sealed_receipt(out,q,ident)
        gate=None
    expected_chunks=(len(rows)+24)//25
    if len(list((out/'chunks').glob('*.json')))!=expected_chunks: raise ValueError('Chunk count')
    for index,start in enumerate(range(0,len(rows),25)):check_chunk(out,index,ids[start:start+25],ident)
    return dict(status='QWEN_DEVELOPMENT100_INDEPENDENT_ARTIFACT_AUDIT_PASS' if partition=='development' else 'QWEN_TEST2000_PUBLIC_INTEGRITY_PASS_PENDING_AUTHORIZED_UNSEAL',
        records=len(rows),chunks=expected_chunks,resource_gate=gate,test_outcomes_decrypted=False,
        analysis_lock_sha256=ident['analysis_lock_sha256'],cohort_sha256=ident['cohort_sha256'])


def run(args):
    # Authorization guard precedes private data access, downloads and model allocation.
    if args.partition=='development' and not args.execute_development_gpu: raise ValueError('Separate pretrained development100 approval required')
    if args.partition=='sealed_test':
        if not args.execute_test_gpu: raise ValueError('Separate test2000 approval required')
        if not args.development_output or not args.development_data: raise ValueError('Independent successful development required')
        audit(args.development_output,args.development_data,'development')
    cfg,lock,rows=rows_for(args.data,args.partition);ident=identity(args.data,args.partition)
    out=args.out;out.mkdir(parents=True,exist_ok=True);mp=out/'manifest.json'
    tok=a.tokenizer(args.tokenizer_metadata)
    for row in rows:verify_plan(tok,row)
    if mp.exists():
        manifest=json.loads(mp.read_text())
        if manifest['identity']!=ident:raise ValueError('Incompatible resume identity')
    else:manifest=dict(identity=ident,sessions=[]);a.write_json(mp,manifest)
    done={}
    if args.partition=='development':
        from safetensors.torch import load_file
        existing=[cp.load_record(out,r['question_id']) for r in rows]
        if any(x is not None for x in existing):
            ctx=load_file(str(out/'provenance/context.safetensors'))
            for row,pair in zip(rows,existing):
                if pair:validate_record(row,*pair,ctx['head'],ctx['gamma'],tok);done[row['question_id']]=pair[0]
            if not resource_gate(list(done.values()),sum(s['loading_seconds'] for s in manifest['sessions']))['pass_gate']: raise ValueError('Saved resource gate failed; no automatic retry')
    else:
        done={r['question_id']:True for r in rows if sealed_receipt(out,r['question_id'],ident) is not None}
    # Complete committed chunks can be finalized after a disconnect without inference.
    for index,start in enumerate(range(0,len(rows),25)):
        chunk_ids=[r['question_id'] for r in rows[start:start+25]]
        if all(q in done for q in chunk_ids):check_chunk(out,index,chunk_ids,ident,write=True)
    if args.partition=='development' and len(done)>=10 and not (out/'first10_gate.json').exists():
        if not all(r['question_id'] in done for r in rows[:10]):raise ValueError('Non-prefix resume membership')
        a.write_json(out/'first10_gate.json',dict(status='FIRST10_INDEPENDENT_MATH_EVALUATOR_CHECKPOINT_PASS',records=10))
    if len(done)==len(rows):
        result=audit(out,args.data,args.partition);a.write_json(out/'validation_report.json',result);return result
    if any((out/'staging').glob('*')): raise ValueError('Uncommitted staging needs CPU review; no regeneration')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'T4' not in torch.cuda.get_device_name(0): raise ValueError('One visible T4 GPU0 required')
    if os.environ.get('KAGGLE_KERNEL_RUN_TYPE')!='Batch': raise ValueError('Save Version / Save & Run All batch required')
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip(): raise ValueError('Dirty execution source')
    versions={k:importlib.metadata.version(k) for k in cfg['runtime']};versions['cryptography']=importlib.metadata.version('cryptography')
    import platform
    if versions!=dict(cfg['runtime'],cryptography='50.0.2') or platform.python_version()!='3.11.13': raise ValueError('Pinned Python/GPU runtime')
    torch.manual_seed(4995);torch.cuda.manual_seed_all(4995);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen2 import modeling_qwen2
    from safetensors.torch import save_file,load_file
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(cfg['model']['id'],revision=cfg['model']['model_revision'],torch_dtype=torch.float16,
        device_map='cuda:0',low_cpu_mem_usage=True,attn_implementation='eager',trust_remote_code=False,cache_dir=str(ROOT/'.hf-cache')).eval()
    torch.cuda.synchronize();loading=time.perf_counter()-started
    loading_allocated=torch.cuda.max_memory_allocated();loading_reserved=torch.cuda.max_memory_reserved();head,gamma=a.active_context(model)
    context_path=out/'provenance/context.safetensors';context_path.parent.mkdir(parents=True,exist_ok=True)
    if context_path.exists():
        prior=load_file(str(context_path))
        if not torch.equal(prior['head'],head) or not torch.equal(prior['gamma'],gamma): raise ValueError('Resume active head/gamma mismatch')
    else:save_file({'head':head,'gamma':gamma},str(context_path))
    (out/'provenance/NOTICE_QWEN.txt').write_text('Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.\n')
    immutable_json(out/'provenance/context.json',dict(model_revision=cfg['model']['model_revision'],head_sha256=a.tensor_sha(head),gamma_sha256=a.tensor_sha(gamma),safetensors_sha256=a.sha(context_path),head_tied=True))
    for name in cfg['model']['metadata_sha256']:
        dest=out/'provenance/model_metadata'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and a.sha(dest)!=cfg['model']['metadata_sha256'][name]:raise ValueError('Resume tokenizer metadata')
        if not dest.exists():shutil.copyfile(args.tokenizer_metadata/name,dest)
    for rel in lock['source_sha256']:
        dest=out/'provenance/source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
    shutil.copyfile(inspect.getsourcefile(modeling_qwen2),out/'provenance/modeling_qwen2.py')
    immutable_json(out/'provenance/generation_upstream.json',model.generation_config.to_dict())
    gc=a.generation();immutable_json(out/'provenance/generation_effective.json',gc.to_dict())
    immutable_json(out/'provenance/runtime.json',dict(identity=ident,python=platform.python_version(),versions=versions,CPU_threads=torch.get_num_threads(),
        run_type=os.environ.get('KAGGLE_KERNEL_RUN_TYPE'),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),working_tree_status='',
        torch_cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
        tf32=False,seed=4995,generation_config_sha256=a.sha(out/'provenance/generation_effective.json')))
    manifest['sessions'].append(dict(loading_seconds=loading,loading_peak_allocated_bytes=loading_allocated,loading_peak_reserved_bytes=loading_reserved,model_allocations=1,pending=len(rows)-len(done)));a.write_json(mp,manifest)
    if torch.cuda.max_memory_reserved()/2**30>=13: raise ValueError('Loading reserved memory gate')
    for index,start in enumerate(range(0,len(rows),25)):
        for row in rows[start:start+25]:
            if row['question_id'] in done:continue
            qstart=time.perf_counter();plan=verify_plan(tok,row);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();clock=time.perf_counter()
            inputs=tok(plan['answer_prompt'],add_special_tokens=False,return_tensors='pt',truncation=False).to(model.device)
            if inputs.input_ids[0].tolist()!=plan['answer_input_ids']:raise ValueError('Generation input IDs')
            with torch.inference_mode():output=model.generate(**inputs,generation_config=gc)
            ids=output[0,len(plan['answer_input_ids']):].detach().cpu().tolist()
            answer=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip();torch.cuda.synchronize();gen_seconds=time.perf_counter()-clock;del inputs,output
            clock=time.perf_counter();states,native=a.assessment(model,tok,plan);torch.cuda.synchronize();assessment_seconds=time.perf_counter()-clock
            clock=time.perf_counter();scores,tensors=a.readouts(states,head,gamma);cpu_seconds=time.perf_counter()-clock;tensors.update(native)
            evaluation=evaluate_answer(answer,row);stop=bool(ids) and ids[-1] in [151645,151643]
            record=dict(row,plan=plan,generated_answer=answer,generated_token_ids=ids,generated_tokens=len(ids),stop_reason='eos' if stop else 'max_new_tokens',
                hit_length_limit=len(ids)==128 and not stop,evaluation=evaluation,correct=evaluation['primary_rouge_correct'],scientific_scores=scores,native_scores=a.summarize(native['native_p_yes_fp16']),
                state_sha256=a.tensor_sha(states),head_sha256=a.tensor_sha(head),gamma_sha256=a.tensor_sha(gamma),generation_seconds=gen_seconds,assessment_seconds=assessment_seconds,
                scientific_CPU_seconds=cpu_seconds,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),query_seconds=0.)
            validate_record(row,record,tensors,head,gamma,tok);record['query_seconds']=time.perf_counter()-qstart
            if args.partition=='development':cp.save_record(out,row['question_id'],record,tensors)
            else:commit_sealed(out,row['question_id'],record,tensors,ident)
            done[row['question_id']]=record if args.partition=='development' else True
            if record['peak_cuda_reserved_bytes']>=13*2**30 or time.perf_counter()-started>14400:
                raise ValueError('Hard memory/session-time gate; retain committed checkpoint and stop')
            if args.partition=='development':
                if len(done)==10:
                    # Independent F64/evaluator replay of all first-ten durable checkpoints before query11.
                    for first in rows[:10]:validate_record(first,*cp.load_record(out,first['question_id']),head,gamma,tok)
                    a.write_json(out/'first10_gate.json',dict(status='FIRST10_INDEPENDENT_MATH_EVALUATOR_CHECKPOINT_PASS',records=10))
                if len(done)>=10:
                    gate=resource_gate(list(done.values()),sum(s['loading_seconds'] for s in manifest['sessions']));a.write_json(out/'resource_gate.json',gate)
                    if not gate['pass_gate']:raise ValueError('Measured resource gate: stop, preserve checkpoints')
        check_chunk(out,index,[r['question_id'] for r in rows[start:start+25]],ident,write=True)
        a.write_json(out/'progress.json',dict(records=len(done),chunks=index+1,partition=args.partition));print('Committed Qwen chunk',index+1,flush=True)
    report=audit(out,args.data,args.partition);a.write_json(out/'validation_report.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['preflight','run','audit']);p.add_argument('--partition',choices=['development','sealed_test'],default='development')
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tokenizer-metadata',type=Path,default=a.METADATA)
    p.add_argument('--execute-development-gpu',action='store_true');p.add_argument('--execute-test-gpu',action='store_true');p.add_argument('--development-output',type=Path);p.add_argument('--development-data',type=Path)
    p.add_argument('--audit-report',type=Path);args=p.parse_args();torch.set_num_threads(1)
    if args.action=='run':result=run(args)
    elif args.action=='audit':
        before={str(x):a.sha(x) for x in args.out.rglob('*') if x.is_file()};result=audit(args.out,args.data,args.partition)
        if before!={str(x):a.sha(x) for x in args.out.rglob('*') if x.is_file()}:raise ValueError('Audit mutated raw capture')
    else:
        if args.partition!='development':raise ValueError('No test contents opened by development preflight')
        cfg,lock,rows=rows_for(args.data,args.partition);tok=a.tokenizer(args.tokenizer_metadata)
        for row in rows:verify_plan(tok,row)
        result=dict(status='QWEN_DEVELOPMENT100_TOKENIZER_PREFLIGHT_PASS',records=100,model_loaded=False,test_data_accessed=False)
        a.write_json(args.out/'preflight.json',result)
    if args.audit_report:
        if args.audit_report.resolve().is_relative_to(args.out.resolve()):raise ValueError('Audit report must be outside raw capture')
        a.write_json(args.audit_report,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
