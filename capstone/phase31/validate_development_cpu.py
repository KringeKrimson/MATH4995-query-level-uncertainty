"""Bounded development-preparation CPU tests. Never execute reserved-model inference."""
import copy,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from safetensors.torch import load_file
from capstone.extension_g import development as d,readouts as g
from capstone.triviaqa_v2 import workflow as w

def reject(fn):
    try:fn()
    except (ValueError,RuntimeError):return
    raise AssertionError('Invalid input accepted')

def main():
    torch.set_num_threads(1);checks={};data=ROOT/'outputs/research-cohort-v1/sealed/development.jsonl';lock,rows,t=d.setup(data)
    assert len(rows)==500 and all(r['partition']=='development' for r in rows) and len(t)==33 and t[-1]==1
    assert w.sha(ROOT/lock['temperature_file'])=='020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c'
    reject(lambda:d.setup(ROOT/'outputs/phase3-reference-input/reference-questions.jsonl'))
    assert not lock['execution_authorized'] and not lock['test_access_authorized']
    checks['exact_development_membership_only_and_actual_immutable_reference_temperature_binding']=True
    base=ROOT/'outputs/phase22-execution-2026-10-24/gpu-version-361559028/raw/triviaqa-debug32-v2'
    before={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()};weights=load_file(str(base/'provenance/readout_context/weights.safetensors'));head=weights['yes_no_head_rows_fp16'];gamma=weights['final_rmsnorm_weight_fp16']
    cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json');debug=w.read_jsonl(ROOT/'capstone/triviaqa_v2/data/debug32.jsonl')
    for row in debug:
        source=base/'records'/row['question_id'];original=json.loads(source.with_suffix('.json').read_text());cache=torch.load(source.with_suffix('.pt'),map_location='cpu',weights_only=True)
        state_sha=g.tensor_sha(cache['hidden_selected']);scores,extra=d.readout_cache(cache['hidden_selected'],head,gamma,t)
        tensors=dict(cache,**extra);record=dict(original,role='development_only',temperature_sha256=lock['temperature_sha256'],scientific_scores=scores,state_sha256=state_sha)
        d.validate_record(row,record,tensors,cfg,head,gamma,t)
        assert record['generated_answer']==original['generated_answer'] and record['evaluation']==original['evaluation'] and record['correct']==original['correct'] and g.tensor_sha(cache['hidden_selected'])==state_sha
    checks['all32_exposed_caches_shared_answers_labels_states_33x3_and_four_math_readouts']=True
    reject(lambda:d.validate_record(row,dict(record,correct=1-record['correct']),tensors,cfg,head,gamma,t))
    reject(lambda:d.validate_record(row,dict(record,generated_answer='A changed answer'),tensors,cfg,head,gamma,t))
    reject(lambda:d.validate_record(row,dict(record,temperature_sha256='changed'),tensors,cfg,head,gamma,t))
    corrupt=dict(tensors);corrupt['R1_p_yes']=corrupt['R1_p_yes'].clone();corrupt['R1_p_yes'][-1,-1]+=.001
    reject(lambda:d.validate_record(row,record,corrupt,cfg,head,gamma,t))
    changed=t.clone();changed[0]*=2;reject(lambda:d.validate_record(row,record,tensors,cfg,head,gamma,changed))
    checks['answer_label_temperature_and_final_control_corruption_rejected']=True
    # Synthetic metadata fixtures using an exposed continuation, no new generation.
    cap=copy.deepcopy(record);cap['generated_token_ids']=[7]*128;cap['generated_tokens']=128;cap['hit_length_limit']=False;cap['stop_reason']='eos'
    reject(lambda:d.validate_record(row,cap,tensors,cfg,head,gamma,t))
    checks['generation_stop_and_cap_contract_not_silently_changed']=True
    reject(lambda:d.run(SimpleNamespace(execute_development_gpu=False),rows,cfg,t))
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    assert tok.decode(record['generated_token_ids'],skip_special_tokens=True).strip()==record['generated_answer']
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);d.save_record(out,row['question_id'],record,tensors)
        saved_r,saved_t=d.load_record(out,row['question_id']);d.validate_record(row,saved_r,saved_t,cfg,head,gamma,t)
        d.pack_chunk(out,0,[row['question_id']]);d.verify_chunk(out,0,[row['question_id']])
    checks['development_tensor_and_scientific_score_checkpoint_roundtrip']=True
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);ident=d.identity(data);w.write_json(out/'manifest.json',{'identity':ident,'sessions':[]})
        with patch.object(d,'load_record',return_value=({},{})),patch.object(d,'audit',return_value={'fixture':'complete'}),patch('transformers.AutoTokenizer.from_pretrained',return_value=tok),patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('Pretrained model must not load')):
            assert d.run(SimpleNamespace(execute_development_gpu=True,out=out,data=data),rows,cfg,t)=={'fixture':'complete'}
        bad=copy.deepcopy(ident);bad['temperature_sha256']='changed';w.write_json(out/'manifest.json',{'identity':bad})
        reject(lambda:d.run(SimpleNamespace(execute_development_gpu=True,out=out,data=data),rows,cfg,t))
    checks['explicit_GPU_gate_complete_checkpoint_no_model_and_changed_identity_stop']=True
    assert before=={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}
    checks['prior_pretrained_debug_outputs_unchanged']=True
    result={'status':'DEVELOPMENT_PREPARATION_CPU_PASS','checks':checks,'real_development_model_inference':False,'test_data_opened':False,'reference_temperature_modified':False,'fixtures':'Exposed debug32 continuations/states and synthetic checkpoint metadata; reserved development questions only used for membership/tokenizer preflight. No per-variant performance analysis.'}
    w.write_json(ROOT/'capstone/phase31/evidence/development_cpu_validation.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
