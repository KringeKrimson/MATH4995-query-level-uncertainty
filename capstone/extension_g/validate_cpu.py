"""Scientific CPU tests: synthetic data + exposed debug32 only; no research outcomes."""
import copy,json,math,tempfile,sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from capstone.extension_g import readouts as g,reference as ref,checkpoints as cp
from capstone.triviaqa_v2 import workflow as w

def reject(fn):
    try:fn()
    except (ValueError,RuntimeError,FileNotFoundError):return
    raise AssertionError('Invalid input accepted')

def independent(h,head,gamma):
    h=h.squeeze(1).double().numpy();head=head.double().numpy();gamma=gamma.double().numpy();out={}
    for name in ['R0','R1','R2']:
        states=h.copy()
        if name!='R0':
            states[:-1]/=np.sqrt(np.mean(states[:-1]**2,axis=-1,keepdims=True)+1e-5)
            if name=='R2':states[:-1]*=gamma
        logits=np.empty((len(h),3,2))
        for l in range(len(h)):
            for t in range(3):
                for c in range(2):logits[l,t,c]=math.fsum(float(x)*float(y) for x,y in zip(states[l,t],head[c]))
        out[name]=logits[:,:,0]-logits[:,:,1]
    return out

def main():
    torch.set_num_threads(1);torch.manual_seed(4995);checks={}
    before_sources={str(p):w.sha(p) for p in [ROOT/'capstone/triviaqa/workflow.py',ROOT/'capstone/triviaqa_v2/workflow.py',ROOT/'ql_uncertainty/internal_confidence.py',ROOT/'capstone/research/2026-10-14_RESEARCH_DIRECTIONS_EXPANDED.md']}
    cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    lock=json.loads((ROOT/'capstone/phase3/protocol_v1.json').read_text());manifest=json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text())
    rows=ref.load_rows(ROOT/'outputs/research-cohort-v1/reference/questions.jsonl')
    assert len(rows)==500 and not any({'answer','aliases','canonical_answer','correct'}&set(r) for r in rows)
    assert lock['cohort_manifest_sha256']==w.sha(ROOT/'capstone/phase3/cohort_manifest_v1.json')
    assert lock['analysis']['test_n']==2000 and lock['analysis']['bootstrap']=={'replicates':10000,'seed':4995,'rng':'NumPy PCG64','method':'paired_class_stratified_query_percentile','confidence':.95}
    assert lock['analysis']['practical_margin_auroc']==.01 and not lock['permissions']['GPU_execution']
    checks['reserved_membership_label_free_reference_and_unchanged_analysis_lock']=True
    h=torch.randn(33,1,3,24).half();h[0]*=100;h[1]*=.0001
    head=torch.randn(2,24).half();gamma=torch.linspace(.3,1.9,24).half();copies=[x.clone() for x in [h,head,gamma]]
    t=torch.logspace(-1,1,33);t[-1]=1
    result=g.scientific_readouts(h,head,gamma,t)
    expected=independent(h,head,gamma)
    for name in ['R0','R1','R2']:
        np.testing.assert_allclose(result[name]['margins'].numpy(),expected[name],rtol=2e-5,atol=2e-4)
    assert all(torch.equal(x,y) for x,y in zip([h,head,gamma],copies))
    assert torch.equal(result['R0']['margins'],g.raw_logits(h,head)[:,:,0]-g.raw_logits(h,head)[:,:,1])
    checks['raw_RMS_only_full_gamma_independent_F64_mathematical_references_and_no_mutation']=True
    assert all(torch.equal(v['p_yes'][-1],result['R0']['p_yes'][-1]) and torch.equal(v['margins'][-1],result['R0']['margins'][-1]) and v['top_right']==result['R0']['top_right'] for v in result.values())
    assert not torch.equal(result['R1']['margins'][:-1],result['R2']['margins'][:-1])
    checks['all_four_final_rows_bitwise_identical_gamma_nontrivial_and_no_double_norm']=True
    lw,tw=g.weights(33)
    for name,v in result.items():
        manual=math.fsum(float(v['p_yes'][l,t])*float(lw[l])*float(tw[t]) for l in range(33) for t in range(3))
        assert abs(v['ic']-manual)<=1e-12 and abs(lw.sum()-1)<=1e-12 and abs(tw.sum()-1)<=1e-12
        assert torch.isfinite(v['p_yes']).all() and ((v['p_yes']>=0)&(v['p_yes']<=1)).all()
    from ql_uncertainty.internal_confidence import compute_positional_attention
    np.testing.assert_array_equal(lw,compute_positional_attention(33,32,w=1));np.testing.assert_array_equal(tw,compute_positional_attention(3,2,w=1))
    checks['original_attenuation_and_independent_common_IC_reconstruction']=True
    for bad in [torch.zeros(33),torch.ones(32),torch.full((33,),float('nan'))]:reject(lambda:g.scientific_readouts(h,head,gamma,bad))
    bad=torch.ones(33);bad[-1]=2;reject(lambda:g.scientific_readouts(h,head,gamma,bad))
    reject(lambda:g.scientific_readouts(h[:,:,0:2],head,gamma))
    checks['invalid_dimensions_temperatures_and_nonfinite_inputs_rejected']=True
    ids=[f'synthetic-{i}' for i in range(500)];margins=torch.randn(500,33,3);prov={'partition':'reference','cohort_manifest_sha256':'synthetic','context_weights_sha256':'synthetic','source_identity_sha256':'synthetic','fixture_only':True}
    fitted=g.fit_reference_temperatures(margins,ids,ids,prov)
    scales=np.sqrt(np.mean(margins.double().numpy()**2,axis=(0,2)));temps=np.maximum(scales,1e-6)/max(scales[-1],1e-6);temps[-1]=1
    np.testing.assert_allclose(temps,fitted['temperatures_float64'],rtol=1e-12,atol=1e-12)
    assert fitted['kind']=='SYNTHETIC_FIXTURE_ONLY' and not fitted['labels_used'] and fitted['temperatures_applied_float32'][-1]==1
    reject(lambda:g.fit_reference_temperatures(margins,ids,ids,dict(prov,partition='development')))
    reject(lambda:g.fit_reference_temperatures(margins,ids,ids,dict(prov,labels=[1])))
    reject(lambda:g.fit_reference_temperatures(margins[:499],ids[:499],ids,prov))
    reject(lambda:g.fit_reference_temperatures(margins,ids[:-1]+ids[:1],ids,prov))
    zeros=g.fit_reference_temperatures(torch.zeros_like(margins),ids,ids,prov);assert zeros['temperatures_applied_float32']==[1.]*33
    checks['reference_only_500_temperature_fit_independent_reduction_floor_and_contamination_rejection']=True
    exact=[Fraction(x,7) for x in [-100,-1,0,1,100]]
    for temp in [Fraction(1,100),Fraction(3,2),Fraction(100)]:assert all((a<b)==(a/temp<b/temp) for a in exact for b in exact)
    p=torch.sigmoid(torch.tensor([90.,100.],dtype=torch.float32));assert p[0]==p[1]==1
    q=torch.sigmoid(torch.tensor([-100.,-90.,0.,90.,100.],dtype=torch.float32)/2)
    assert (q[1:]>=q[:-1]).all()
    checks['R3_exact_arithmetic_rank_invariance_and_float32_sigmoid_saturation_ties_explicit']=True
    from safetensors.torch import load_file
    base=ROOT/'outputs/phase22-execution-2026-10-24/gpu-version-361559028/raw/triviaqa-debug32-v2'
    fingerprints={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}
    context=load_file(str(base/'provenance/readout_context/weights.safetensors'));max_errors={n:0. for n in ['R0','R1','R2']};original_gap=0.
    for p in sorted((base/'records').glob('*.json')):
        record=json.loads(p.read_text());cache=torch.load(p.with_suffix('.pt'),map_location='cpu',weights_only=True)
        state=cache['hidden_selected'];fingerprint=g.tensor_sha(state)
        out=g.scientific_readouts(state,context['yes_no_head_rows_fp16'],context['final_rmsnorm_weight_fp16'],torch.tensor(fitted['temperatures_applied_float32']))
        # This fixture temperature is not a study estimate and is never frozen for research.
        independent_values=independent(state,context['yes_no_head_rows_fp16'],context['final_rmsnorm_weight_fp16'])
        for name in ['R0','R1','R2']:
            max_errors[name]=max(max_errors[name],float(np.max(np.abs(out[name]['margins'].numpy()-independent_values[name]))))
            np.testing.assert_allclose(out[name]['margins'].numpy(),independent_values[name],rtol=2e-5,atol=2e-4)
        assert g.tensor_sha(state)==fingerprint and all(v['p_yes'].shape==(33,3) for v in out.values())
        assert record['selected_positions']==list(range(len(record['assessment_input_ids'])-3,len(record['assessment_input_ids'])))
        w.validate_record(record,cache,1e-5)
        original_gap=max(original_gap,abs(out['R0']['ic']-record['ic']))
    fixture_record={k:v for k,v in record.items() if k in {'question_id','question','question_sha256','assessment_messages','assessment_prompt','assessment_input_ids','assessment_tokens','selected_positions','selected_relative_positions','selected_tokens','selected_token_ids','retained_start','top_right','naive_average','ic','reconstructed_ic','p_yes_layer_selected','layer_weights','token_weights','layer_indices'}}
    fixture_row={k:fixture_record[k] for k in ['question_id','question','question_sha256']}
    fixture_record.update(role='reference_unlabeled',state_sha256=g.tensor_sha(cache['hidden_selected']))
    raw=g.raw_logits(cache['hidden_selected'],context['yes_no_head_rows_fp16']);margin=raw[:,:,0]-raw[:,:,1]
    fixture_record['raw_margin_sha256']=g.tensor_sha(margin)
    fixture_tensors=dict(cache,scientific_R0_logits=raw,scientific_R0_margins=margin)
    ref.validate(fixture_row,fixture_record,fixture_tensors,cfg)
    reject(lambda:ref.validate(fixture_row,dict(fixture_record,correct=1),fixture_tensors,cfg))
    reject(lambda:ref.validate(fixture_row,dict(fixture_record,selected_positions=[0,1,2]),fixture_tensors,cfg))
    checks['real_exposed_tensor_reference_record_validation_rejects_labels_and_position_corruption']=True
    assert fingerprints=={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}
    checks['all32_exposed_cache_indexing_same_states_answers_labels_immutable_FP16_separate_and_F64_math']=True
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'run';tensor={'h':h};r={'question_id':'fixture','role':'reference_unlabeled'}
        cp.save_record(path,'fixture',r,tensor);assert torch.equal(cp.load_record(path,'fixture')[1]['h'],h)
        reject(lambda:cp.save_record(path,'fixture',r,tensor));reject(lambda:cp.load_record(path,'../fixture'))
        chunk=cp.pack_chunk(path,0,['fixture']);assert cp.pack_chunk(path,0,['fixture'])==chunk
        (path/'chunks/chunk-000.json').unlink();recovered=cp.pack_chunk(path,0,['fixture']);assert recovered['archive_sha256']==chunk['archive_sha256'] and recovered['recovered_sidecar_without_inference']
        assert cp.verify_chunk(path,0,['fixture'])==recovered
        cp.restore(path,Path(tmp)/'restored');assert cp.load_record(Path(tmp)/'restored','fixture')[0]==cp.load_record(path,'fixture')[0]
        reject(lambda:cp.restore(path,Path(tmp)/'restored'))
        (path/'records/fixture/states.pt').write_bytes(b'corrupt');reject(lambda:cp.load_record(path,'fixture'))
    checks['atomic_record_roundtrip_no_overwrite_chunk_idempotence_restore_and_corruption_rejection']=True
    from transformers import AutoTokenizer,AutoConfig,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    debug=w.read_jsonl(ROOT/'capstone/triviaqa_v2/data/debug32.jsonl')[0];plan=w.prompts(tok,debug['question'],cfg)
    assert ref.token_plan(tok,debug,cfg)=={k:v for k,v in plan.items() if not k.startswith('answer_')}
    tiny=AutoConfig.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False)
    tiny.hidden_size=32;tiny.intermediate_size=64;tiny.num_hidden_layers=2;tiny.num_attention_heads=4;tiny.num_key_value_heads=4;tiny._attn_implementation='eager'
    model=AutoModelForCausalLM.from_config(tiny).eval();before={k:g.tensor_sha(v) for k,v in model.state_dict().items()}
    score1,state1=w.score(model,tok,plan['assessment_prompt'],expected_layers=3)
    with torch.inference_mode():model.generate(**tok(plan['answer_prompt'],return_tensors='pt'),do_sample=False,num_beams=1,max_new_tokens=2,pad_token_id=32000,eos_token_id=cfg['answer_generation']['eos_token_id'])
    score2,state2=w.score(model,tok,plan['assessment_prompt'],expected_layers=3)
    assert score1==score2 and all(torch.equal(state1[k],state2[k]) for k in state1) and before=={k:g.tensor_sha(v) for k,v in model.state_dict().items()}
    checks['random_tiny_CPU_assessment_prefill_identical_before_after_generation_no_model_mutation']=True
    reject(lambda:ref.run(SimpleNamespace(execute_reference_gpu=False),rows,cfg))
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);data=ROOT/'outputs/research-cohort-v1/reference/questions.jsonl';ident=ref.identity(data)
        w.write_json(out/'manifest.json',{'identity':ident,'sessions':[]})
        with patch.object(ref,'load_record',return_value=({},{})),patch.object(ref,'validate'),patch.object(ref,'audit',return_value={'fixture':'completed'}),patch('transformers.AutoTokenizer.from_pretrained',return_value=tok),patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('Pretrained model allocation forbidden in CPU test')):
            assert ref.run(SimpleNamespace(execute_reference_gpu=True,out=out,data=data),rows,cfg)=={'fixture':'completed'}
        bad=copy.deepcopy(ident);bad['data_sha256']='wrong';w.write_json(out/'manifest.json',{'identity':bad})
        reject(lambda:ref.run(SimpleNamespace(execute_reference_gpu=True,out=out,data=data),rows,cfg))
    checks['explicit_GPU_gate_complete_checkpoint_no_model_and_identity_mismatch_before_allocation']=True
    assert before_sources=={str(p):w.sha(Path(p)) for p in before_sources}
    result={'status':'PHASE3_CPU_SCIENTIFIC_VALIDATION_PASS','checks':checks,'debug32_FP32_margin_max_abs_error_vs_F64':max_errors,'debug32_max_scientific_R0_IC_minus_original_FP16_IC_abs':original_gap,'mathematical_tolerance':{'rtol':2e-5,'atol':2e-4},'test_data_used':'synthetic and already exposed debug32 only; reference questions tokenizer-only','research_temperatures_fitted':False,'reference_GPU_executed':False,'development_test_outcomes_accessed':False,'original_artifacts_and_sources_unchanged':True,'untested':'Actual500 pretrained assessment execution, GPU interruptions and runtime/memory remain unexecuted. Synthetic fixture temperatures are not research temperatures.'}
    w.write_json(ROOT/'capstone/phase3/evidence/cpu_validation.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
