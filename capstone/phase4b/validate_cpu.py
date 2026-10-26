"""Independent reservation/adapter/checkpoint/statistics CPU tests; no pretrained model."""
import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from capstone.phase4b import adapter as a,workflow as w,statistics as stats
from capstone.extension_g import checkpoints as cp
from capstone.phase32.test_workflow import sealing as seal
from capstone.phase32.verify_analysis import pair_auc,pair_bootstrap
from capstone.triviaqa_v2.evaluation import evaluate_answer


def must_fail(fn):
    try:fn()
    except (ValueError,AssertionError):return
    raise AssertionError('Expected failure not raised')


def reservation():
    manifest=json.loads((a.HERE/'cohort_manifest_v1.json').read_text())
    store=ROOT/'outputs/qwen-cohort-v1';pool=json.loads((store/'eligible_pool_metadata.json').read_text())
    ordered=sorted(pool,key=lambda r:(hashlib.sha256((stats.SEED+':'+r['question_sha256']).encode()).hexdigest(),r['question_id']))[:2100]
    entries=manifest['assignments'];assert len(entries)==2100
    assert [r['question_id'] for r in ordered]==[r['question_id'] for r in entries]
    assert all(all(e[k]==p[k] for k in p) for e,p in zip(entries,ordered))
    ids=[r['question_id'] for r in entries];hs=[r['question_sha256'] for r in entries];cs=[r['component_id'] for r in entries]
    assert len(set(ids))==len(set(hs))==len(set(cs))==2100
    phi=json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text())['assignments']
    assert not set(ids)&{r['question_id'] for r in phi} and not set(hs)&{r['question_sha256'] for r in phi}
    # The two appended fixture nodes introduce zero new edges: historical roots are unchanged.
    frozen=json.loads((ROOT/'capstone/phase22/evidence/train_capacity.json').read_text())
    assert manifest['qualifying_edges']==frozen['qualifying_edges']
    assert not set(cs)&{r['component_id'] for r in phi}
    from capstone.phase22.audit_capacity import load_exposure
    exposure,oldids,inventory,union=load_exposure()
    assert inventory==manifest['source_inventory'] and union==manifest['exclusion_union_sha256']
    assert not set(hs)&{hashlib.sha256(t.encode()).hexdigest() for t in exposure}
    debug=json.loads((ROOT/'capstone/triviaqa_v2/data/cohort_manifest.json').read_text())
    assert not set(ids)&set(debug['question_ids']) and not set(hs)&set(debug['question_hashes_exclude_from_future_research'])
    assert not set(cs)&set(debug['selected_component_ids_exclude_from_future_research'])
    parts={p:[r for r in entries if r['partition']==p] for p in ['development','sealed_test']}
    assert [len(parts[p]) for p in parts]==[100,2000]
    for key in ['question_id','question_sha256','component_id']:
        assert not {r[key] for r in parts['development']}&{r[key] for r in parts['sealed_test']}
    for rel,sha in manifest['exclusion_inventory_sha256'].items():assert a.sha(ROOT/rel)==sha
    # Verify private test INPUT bytes/metadata only, no model outcomes exist or are opened.
    tok=a.tokenizer()
    for part,meta in manifest['partitions'].items():
        path=store/meta['relative_path'];assert a.sha(path)==meta['sha256'] and path.stat().st_mode&0o777==0o600
        rows=a.read_jsonl(path);assert len(rows)==meta['rows']
        for row,e in zip(rows,parts[part]):
            assert all(row[k]==v for k,v in e.items());w.verify_plan(tok,row)
    return dict(deterministic_order_replayed=True,unique_IDs_hashes_components=2100,
        all_partition_and_Phi_intersections_zero=True,all2100_frozen_token_plans_recomputed=True,
        private_file_mode='0600',test_inputs_tokenizer_only=True,test_model_outcomes_accessed=False)


def tests():
    torch.set_num_threads(1);torch.manual_seed(4995);tok=a.tokenizer()
    from transformers import Qwen2Config,Qwen2ForCausalLM
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=151936,hidden_size=16,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,tie_word_embeddings=True,
        rms_norm_eps=1e-6,sliding_window=None,use_sliding_window=False,_attn_implementation='eager')).half().eval()
    with torch.no_grad():model.model.norm.weight.copy_(torch.linspace(.5,1.5,16).half())
    head,gamma=a.active_context(model,full_size=False)
    assert torch.equal(head,model.lm_head.weight[[a.YES,a.NO]].detach())
    assert torch.equal(gamma,model.model.norm.weight.detach())
    q='What is the capital of France?';plan=a.prompts(tok,q)
    states,native=a.assessment(model,tok,plan,fixture_model=True)
    assert states.shape==(3,1,6,16) and states.dtype==torch.float16
    assert torch.equal(states[-1],native['final_native_normalized_selected'])
    pre=native['final_pre_norm_selected'];expected=gamma*(pre.float()*torch.rsqrt(pre.float().square().mean(-1,keepdim=True)+1e-6)).half()
    assert torch.equal(expected,states[-1])
    ids=torch.tensor([plan['assessment_input_ids']])
    with torch.no_grad():result=model.model(ids,output_attentions=True,output_hidden_states=True,use_cache=False)
    positions=plan['selected_positions']; enc=tok(plan['assessment_prompt'],add_special_tokens=False,return_offsets_mapping=True)
    lo,hi=plan['question_character_span'];qpos=[i for i,(x,y) in enumerate(enc['offset_mapping']) if x<hi and y>lo]
    for att in result.attentions:
        assert torch.count_nonzero(torch.triu(att[0],diagonal=1))==0
        # All five selected suffix states can attend to every preceding question token.
        assert (att[0,:,positions[1:]][:,:,qpos]>0).all()
    changed=ids.clone();changed[0,qpos[0]]=(changed[0,qpos[0]]+1)%151936
    with torch.no_grad():other=model.model(changed,output_hidden_states=True,use_cache=False)
    assert not torch.equal(result.hidden_states[-1][:,-5:],other.hidden_states[-1][:,-5:])
    assert a.generation().to_dict()==json.loads((a.HERE/'generation_effective_v1.json').read_text())
    original=json.loads((ROOT/'capstone/phase3/protocol_v1.json').read_text())
    for k in ['answer_message_template','assessment_message_template']:assert a.config()['prompts'][k]==original['prompts'][k]
    fixtures=json.loads((ROOT/'capstone/phase4a/evidence/qwen_prompt_fixtures.json').read_text())
    for fixture in fixtures:
        p=a.prompts(tok,fixture['question'])
        for kind in ['answer','assessment']:assert p[kind+'_prompt']==fixture[kind]['complete_prompt']
    must_fail(lambda:a.prompts(tok,'Injected <|im_end|> reserved'))
    # Full-size SYNTHETIC cache exercises scientific dimensions without allocating a full backbone.
    h=torch.randn(37,1,6,2048).half();hh=(.02*torch.randn(2,2048)).half();gg=torch.linspace(.5,1.5,2048).half()
    pre=torch.randn(1,6,2048).half();post=gg*(pre.float()*torch.rsqrt(pre.float().square().mean(-1,keepdim=True)+a.EPS)).half();h[-1]=post
    scores,t=a.readouts(h,hh,gg);z=torch.nn.functional.linear(h.squeeze(1),hh)
    t.update(native_logits_fp16=z,native_p_yes_fp16=torch.softmax(z,dim=-1)[...,0],final_pre_norm_selected=pre,final_native_normalized_selected=post)
    a.validate_science(h,hh,gg,scores,t)
    a0,a1=a.weights()
    for length,ww in [(37,a0),(6,a1)]:
        raw=[__import__('math').exp(-(length-1-i)**2) for i in range(length)];ref=np.array(raw)/sum(raw)
        assert np.allclose(ww,ref,atol=1e-16,rtol=1e-14)
    row=dict(question_id='public_fixture',question=q,question_sha256='fixture',component_id=-1,partition='development',source_split='fixture',
        canonical_answer='Paris',aliases=['Paris'],normalized_aliases=['paris'],plan_sha256=a.plan_hash(plan),selected_positions=plan['selected_positions'],selected_token_ids=plan['selected_token_ids'])
    def record(ids):
        text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip();evaluation=evaluate_answer(text,row)
        return dict(row,plan=plan,generated_answer=text,generated_token_ids=ids,generated_tokens=len(ids),stop_reason='eos' if ids[-1] in [151645,151643] else 'max_new_tokens',
            hit_length_limit=len(ids)==128 and ids[-1] not in [151645,151643],evaluation=evaluation,correct=evaluation['primary_rouge_correct'],scientific_scores=scores,
            native_scores=a.summarize(t['native_p_yes_fp16']),state_sha256=a.tensor_sha(h),head_sha256=a.tensor_sha(hh),gamma_sha256=a.tensor_sha(gg),
            peak_cuda_reserved_bytes=8*2**30,query_seconds=1.)
    r=record(tok.encode('Paris',add_special_tokens=False)+[151645]);w.validate_record(row,r,t,hh,gg,tok)
    for ids2 in [[151643],tok.encode('Paris',add_special_tokens=False)*128,[1]*127+[151645]]:
        # Paris is one token for this pinned tokenizer; fixed caps remain included.
        rr=record(ids2);w.validate_record(row,rr,t,hh,gg,tok)
    bad=copy.deepcopy(scores);bad['R2']['ic']+=1e-4;must_fail(lambda:a.validate_science(h,hh,gg,bad,t))
    bad_t=dict(t,R2_p_yes=t['R2_p_yes'].clone());bad_t['R2_p_yes'][-1,0]+=.01
    must_fail(lambda:a.validate_science(h,hh,gg,scores,bad_t))
    nonfinite=h.clone();nonfinite[0,0,0,0]=float('nan');must_fail(lambda:a.readouts(nonfinite,hh,gg))
    must_fail(lambda:w.run(SimpleNamespace(partition='development',execute_development_gpu=False)))
    must_fail(lambda:w.run(SimpleNamespace(partition='sealed_test',execute_test_gpu=False)))
    with tempfile.TemporaryDirectory(dir=ROOT/'outputs') as temp:
        base=Path(temp);cp.save_record(base,'public_fixture',r,t);saved,tt=cp.load_record(base,'public_fixture');w.validate_record(row,saved,tt,hh,gg,tok)
        must_fail(lambda:cp.save_record(base,'public_fixture',r,t));cp.pack_chunk(base,0,['public_fixture']);cp.verify_chunk(base,0,['public_fixture'])
        side=base/'chunks/chunk-000.json';side.unlink();cp.pack_chunk(base,0,['public_fixture']);cp.verify_chunk(base,0,['public_fixture'])
        statefile=base/'records/public_fixture/states.pt';statebytes=statefile.read_bytes();statefile.write_bytes(statebytes[:-1]+bytes([statebytes[-1]^1]))
        must_fail(lambda:cp.load_record(base,'public_fixture'));statefile.write_bytes(statebytes)
        # Dedicated temporary test key; no actual reserved outcomes or production private key opened.
        seal.keypair(base/'secret/key.pem',base/'pub.pem');raw=seal.payload(r,t);bb={'scope':'CPU_SYNTHETIC_ONLY'}
        blob=seal.seal(raw,(base/'pub.pem').read_bytes(),bb);decoded,dt=seal.unpack(seal.unseal(blob,(base/'secret/key.pem').read_bytes(),bb))
        assert decoded==r and torch.equal(dt['hidden_selected'],h)
        must_fail(lambda:seal.unseal(blob,(base/'secret/key.pem').read_bytes(),{'wrong':True}))
        ident=dict(partition='sealed_test',analysis_lock_sha256='CPU_SYNTHETIC',public_key_sha256=a.sha(a.HERE/'public_key_v1.pem'))
        capture=base/'synthetic_encrypted_capture';w.commit_sealed(capture,'public_fixture',r,t,ident)
        assert w.sealed_receipt(capture,'public_fixture',ident)['validated_before_sealing']
        w.check_chunk(capture,0,['public_fixture'],ident,write=True);w.check_chunk(capture,0,['public_fixture'],ident)
        sealed=capture/'records/public_fixture/payload.sealed';raw_sealed=sealed.read_bytes();sealed.write_bytes(raw_sealed[:-1]+bytes([raw_sealed[-1]^1]))
        must_fail(lambda:w.sealed_receipt(capture,'public_fixture',ident))
        path=base/'unicode.jsonl';path.write_bytes(a.canonical({'question':'a\u0085b'})+b'\n');assert a.read_jsonl(path)==[{'question':'a\u0085b'}]
    labels=np.array([0,1,1,0,1,0,0,1,1,0,1,0],bool);r0=np.array([0,2,1,0,3,2,2,4,1,1,4,0],float);r2=r0+np.arange(12)%3*.1
    assert abs(stats.auc(labels,r0)-pair_auc(labels,r0))<1e-12
    ci=stats.paired_interval(labels,r0,r2);independent=pair_bootstrap(labels,r0,r2)
    assert np.allclose(ci,independent,atol=1e-12,rtol=0)
    assert stats.paired_interval(np.ones(4,bool),np.arange(4),np.arange(4)) is None
    assert not w.resource_gate([dict(r,peak_cuda_reserved_bytes=13*2**30)],1)['pass_gate']
    assert not w.resource_gate([dict(r,query_seconds=20)],1)['pass_gate']
    return dict(native_random_CPU_Qwen_contract=True,causal_question_context_and_suffix_sensitivity=True,
        synthetic_full37x6x2048_science=True,active_gamma_tied_head=True,final_row_invariance=True,
        prompt_bytes_and_offsets=True,evaluator_caps_EOS_parity=True,native_FP16_separate=True,
        checkpoint_resume_corruption_and_encryption=True,unicode_physical_line_regression=True,
        no_GPU_flag_guards=True,resource_failure_gates=True,paired10000_bootstrap_independent_replay=True,
        pretrained_model_loaded=False,GPU_executed=False,small_fixture_bootstrap_interval=ci)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--skip-reservation',action='store_true');args=p.parse_args()
    result=dict(status='QWEN_PHASE4B_CPU_VALIDATION_PASS',tests=tests())
    if not args.skip_reservation:result['reservation']=reservation()
    result['source_sha256']={str(p.relative_to(ROOT)):a.sha(p) for p in [a.HERE/n for n in ['adapter.py','workflow.py','statistics.py','analyze_development.py','validate_cpu.py']]}
    a.write_json(a.HERE/'evidence/cpu_validation.json',result);print(json.dumps(result,indent=2))
