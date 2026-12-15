"""CPU checks of approved D1/D2 debug32; no pretrained model inference."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import workflow as w


def main():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from ql_uncertainty.internal_confidence import InternalConfidence
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = w.load_config(HERE/'protocol.json')
    rows = w.read_jsonl(HERE/'data/debug32.jsonl')
    checks = {}
    # The official evaluator inserts spaces at punctuation boundaries.
    assert w.normalize_answer('The_Paris—France') == 'paris—france'
    assert w.normalize_answer('The "New_York", City!') == 'new york city'
    gold = {'aliases': ['New York City'], 'normalized_aliases': ['new york city']}
    assert w.legacy.label_answer('The New_York City!', gold) == 1
    assert w.legacy.label_answer('I think New York City', gold) == 0
    assert w.legacy.label_answer('New York City is in the USA', gold) == 0
    checks['strict_official_normalization_alias_match_no_substring'] = True
    assert len(rows)==32 and all(r['partition']=='debug_only' for r in rows)
    checks['frozen_fresh_debug32_identity']=True
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(w.ROOT/'.hf-cache'), local_files_only=True, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    plans = [w.prompts(tokenizer, r['question'], cfg) for r in rows]
    assert all(len(p['selected_positions']) == 3 for p in plans)
    assert all(len(p['assessment_messages']) == len(p['answer_messages']) == 6 for p in plans)
    checks['all_32_pinned_tokenizer_prompt_plans_and_two_examples'] = True
    model_cfg = AutoConfig.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(w.ROOT/'.hf-cache'), local_files_only=True, trust_remote_code=False)
    model_cfg.hidden_size=32; model_cfg.intermediate_size=64; model_cfg.num_hidden_layers=2
    model_cfg.num_attention_heads=4; model_cfg.num_key_value_heads=4; model_cfg._attn_implementation='eager'
    torch.manual_seed(4995); model = AutoModelForCausalLM.from_config(model_cfg).eval()
    measured, tensors = w.score(model, tokenizer, plans[0]['assessment_prompt'], expected_layers=3)
    original = float(InternalConfidence(model, tokenizer, [[3869], [1939]], locality_w=1)
                     .estimate(plans[0]['assessment_prompt'], 3))
    assert abs(original-measured['ic']) <= 1e-12
    assert tensors['hidden_selected'].shape == (3, 1, 3, 32)
    assert tensors['yes_no_logits_selected'].shape == (3, 3, 2)
    expected_rms = (tensors['hidden_selected'].float().square().mean(-1)+model.config.rms_norm_eps).sqrt()
    assert torch.equal(tensors['selected_state_rms_with_epsilon_fp32'], expected_rms)
    checks['random_tiny_cpu_readout_exact_parity_with_unmodified_authors_ic'] = True
    record = {**plans[0], **measured}
    w.validate_record(record,tensors,model.config.rms_norm_eps,layers=3,width=32)
    corrupted = dict(record, ic=record['ic']+.01)
    try:
        w.validate_record(corrupted,tensors,model.config.rms_norm_eps,layers=3,width=32)
        raise AssertionError('Altered saved IC accepted')
    except ValueError:
        pass
    checks['independent_saved_tensor_score_token_and_rms_audit_rejects_altered_ic'] = True
    generation = dict(cfg['answer_generation'], max_new_tokens=2)
    inputs = tokenizer(plans[0]['answer_prompt'], return_tensors='pt')
    with torch.inference_mode():
        generated = model.generate(**inputs, **generation, pad_token_id=32000)
    assert torch.equal(generated[0, :inputs.input_ids.shape[1]], inputs.input_ids[0])
    assert 1 <= generated.shape[1]-inputs.input_ids.shape[1] <= 2
    checks['tiny_cpu_greedy_generate_api_prefix_and_continuation_boundary'] = True
    assert w.auc([0,1], [.1,.9]) == 1
    assert w.auc([0,1], [.9,.1]) == 0
    assert w.auc([0,1], [.5,.5]) == .5
    assert w.auc([1,1], [.1,.9]) is None
    records = [{'correct':y, 'top_right':s, 'naive_average':s, 'ic':s, 'generated_tokens':5, 'hit_length_limit':False, 'question_id':str(s),
        'evaluation':{'primary_rouge_correct':y,'strict_alias_em_correct':y,'max_alias_rouge_correct':y,'max_alias_token_f1':float(y)}} for y,s in [(0,.1),(0,.2),(1,.8),(1,.9)]]
    metrics = w.metrics(records,cfg)
    assert metrics['paired_ic_minus_top_right_95_interval'] == [0,0]
    assert metrics['auroc']['ic'] == 1
    assert w.metrics([records[0]],cfg)['single_class_auroc_undefined'] is True
    checks['known_auc_ties_single_class_and_paired_bootstrap'] = True
    with tempfile.TemporaryDirectory() as temp:
        stem = Path(temp)/'a'
        assert w.valid_saved(stem) is None
        torch.save(tensors, stem.with_suffix('.pt'))
        w.write_json(stem.with_suffix('.json'), {'tensor_sha256':w.sha(stem.with_suffix('.pt'))})
        assert w.valid_saved(stem) is not None
        stem.with_suffix('.pt').write_bytes(b'corrupt')
        try:
            w.valid_saved(stem)
            raise AssertionError('Corruption accepted')
        except ValueError:
            pass
    checks['complete_record_detection_and_corrupt_checkpoint_rejection'] = True
    try:
        w.execute(SimpleNamespace(execute_gpu=False), cfg, rows)
        raise AssertionError('Unrequested GPU execution accepted')
    except ValueError:
        pass
    checks['gpu_execution_requires_explicit_cli_switch'] = True
    extra_checks(w,cfg,rows,tokenizer,checks)
    w.write_json(args.out, {'status':'CPU_APPROVED_DEBUG32_VALIDATION_PASS', 'checks':checks,
        'pretrained_triviaqa_inference_executed':False, 'extension_G_implemented':False,
        'untested':'The new pretrained debug32 job is not established by CPU tests.'})
    print(json.dumps(checks,indent=2))


def extra_checks(w,cfg,rows,tokenizer,checks):
    import csv, hashlib, importlib.util, random, re, shutil
    from unittest.mock import patch
    import torch
    from capstone.triviaqa_v2.evaluation import evaluate_answer, token_f1
    from capstone.phase22.dedup import complete_pairs, duplicate_graph, Components
    oldbase=w.ROOT/'outputs/triviaqa-pilot-execution-2026-10-23/gpu-version-361508749/triviaqa-debug20'
    comparison={r['question_id']:r for r in csv.DictReader((w.ROOT/'capstone/checks/triviaqa_pilot_2026-10-23/evaluator_comparison.csv').open())}
    def lcs_f1(reference,answer):
        a,b=[re.findall(r'[a-z0-9]+',x.lower()) for x in [reference,answer]]
        if not a or not b:return 0.0
        previous=[0]*(len(b)+1)
        for x in a:
            current=[0]
            for j,y in enumerate(b):current.append(previous[j]+1 if x==y else max(previous[j+1],current[-1]))
            previous=current
        return 2*previous[-1]/(len(a)+len(b))
    for row in w.read_jsonl(w.ROOT/'capstone/triviaqa/data/debug20.jsonl'):
        record=json.loads((oldbase/'records'/f"{row['question_id']}.json").read_text())
        measured=evaluate_answer(record['generated_answer'],row)
        assert measured['strict_alias_em_correct']==record['correct']
        assert abs(measured['canonical_rougeL_f1']-float(comparison[row['question_id']]['rougeL_f1_canonical']))<1e-12
        assert abs(measured['max_alias_rougeL_f1']-float(comparison[row['question_id']]['rougeL_f1_max_alias']))<1e-12
        assert abs(measured['canonical_rougeL_f1']-lcs_f1(row['canonical_answer'],record['generated_answer']))<1e-12
    gold={'canonical_answer':'New York City','aliases':['New York City'],'normalized_aliases':['new york city']}
    assert evaluate_answer('',gold)['primary_rouge_correct']==0
    assert token_f1('New York','New York City')==.8
    assert token_f1('red red blue','red blue blue')==2/3
    assert token_f1('','')==0
    # A threshold is strictly greater, without rounding or epsilon adjustment.
    for value,expected in [(.3,0),(.30000000000000004,1),(.29999999999999993,0)]:
        fake=SimpleNamespace(precision=value,recall=value,fmeasure=value)
        with patch('capstone.triviaqa_v2.evaluation.SCORER.score',return_value={'rougeL':fake}):
            assert evaluate_answer('answer',gold)['primary_rouge_correct']==expected
    checks['approved_primary_supplementary_independent_LCS_token_F1_and_strict_threshold']=True
    assert w.score is w.legacy.score and w.prompts is w.legacy.prompts
    checks['original_IC_capture_and_prompt_functions_reused_without_modification']=True
    rng=random.Random(4995)
    bags=[frozenset(rng.sample(range(30),rng.randrange(0,25))) for _ in range(160)]
    bags += [frozenset(range(i)) for i in range(1,26)]
    for p,q in [(4,5),(17,20)]:
        exact={(i,j) for i in range(len(bags)) for j in range(i+1,len(bags)) if bags[i] and bags[j] and
               (p+q)*len(bags[i]&bags[j])>=p*(len(bags[i])+len(bags[j]))}
        assert set(complete_pairs(bags,p,q))==exact
    texts=['what is the capital of france','what is the capital city of france',
           'what is the capital city of germany','a','b','abcd','abcde']
    graph,_=duplicate_graph(texts); exhaustive=Components(len(texts))
    for i,a in enumerate(texts):
        for j,b in enumerate(texts[:i]):
            if min(len(a),len(b))<5:continue
            wa,wb=set(a.split()),set(b.split())
            ca,cb={a[k:k+5] for k in range(len(a)-4)},{b[k:k+5] for k in range(len(b)-4)}
            word=5*min(len(a),len(b))>=4*max(len(a),len(b)) and 9*len(wa&wb)>=4*(len(wa)+len(wb))
            if word or 37*len(ca&cb)>=17*(len(ca)+len(cb)):exhaustive.join(i,j)
    assert all((graph.find(i)==graph.find(j))==(exhaustive.find(i)==exhaustive.find(j)) for i in range(len(texts)) for j in range(len(texts)))
    checks['exact_near_duplicate_retrieval_boundaries_short_strings_and_transitive_graph']=True
    cohort=json.loads((w.HERE/'data/cohort_manifest.json').read_text())
    capacity=json.loads((w.ROOT/'outputs/phase22-capacity/capacity_audit.json').read_text())
    assert capacity['at_least_3000'] and not capacity['research_cohort_reserved']
    assert w.sha(w.ROOT/'outputs/phase22-capacity/capacity_audit.json')==cohort['capacity_audit_sha256']
    assert len(rows)==32 and cohort['permanently_debugging_only']
    assert set(r['question_id'] for r in rows).isdisjoint(r['question_id'] for r in w.read_jsonl(w.ROOT/'capstone/triviaqa/data/debug20.jsonl'))
    checks['train_capacity_and_new_debug32_bound_to_same_exposure_graph_and_no_reservation']=True
    row=w.read_jsonl(w.ROOT/'capstone/triviaqa/data/debug20.jsonl')[4]
    original=json.loads((oldbase/'records'/f"{row['question_id']}.json").read_text())
    assert not original['hit_length_limit']
    tensors=torch.load(oldbase/'records'/f"{row['question_id']}.pt",map_location='cpu',weights_only=True)
    fixture=dict(original,evaluation=evaluate_answer(original['generated_answer'],row),
                 correct=w.label_answer(original['generated_answer'],row),stop_reason='eos')
    plan=w.prompts(tokenizer,row['question'],cfg)
    w.validate_complete_record(row,fixture,tensors,cfg,plan)
    malformed=dict(tensors,selected_state_mean_square_fp32=tensors['selected_state_mean_square_fp32']*1.01)
    try:w.validate_complete_record(row,fixture,malformed,cfg,plan)
    except ValueError:pass
    else:raise AssertionError('RMS corruption accepted')
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp);stem=out/'records'/row['question_id'];stem.parent.mkdir()
        assert w.pending_rows([row],out,cfg,plans={row['question_id']:plan})==[row]
        shutil.copyfile(oldbase/'records'/f"{row['question_id']}.pt",stem.with_suffix('.pt'))
        w.write_json(stem.with_suffix('.json'),fixture)
        assert w.pending_rows([row],out,cfg,plans={row['question_id']:plan})==[]
        args=SimpleNamespace(execute_gpu=True,out=out,data=w.HERE/'data/debug32.jsonl',config=w.HERE/'protocol.json')
        w.write_json(out/'manifest.json',{'identity':w.identity(cfg,args.data),'sessions':[]})
        with patch('transformers.AutoModelForCausalLM.from_pretrained',side_effect=AssertionError('Unexpected pretrained load')):
            w.execute(args,cfg,[row])
            bad=json.loads((out/'manifest.json').read_text());bad['identity']['config']['answer_generation']['max_new_tokens']=64
            w.write_json(out/'manifest.json',bad)
            try:w.execute(args,cfg,[row])
            except ValueError:pass
            else:raise AssertionError('Mismatched resume identity accepted')
        changed=dict(fixture,correct=1-fixture['correct']);w.write_json(stem.with_suffix('.json'),changed)
        try:w.pending_rows([row],out,cfg)
        except ValueError:pass
        else:raise AssertionError('Tampered primary label accepted')
        w.snapshot_sources(w.ROOT,out);w.snapshot_v2_sources(out)
        meta=json.loads((out/'provenance/source_manifest.json').read_text())
        assert 'debug32' in meta['role']
        assert all(w.sha(out/'provenance/source'/name)==digest for name,digest in meta['files_sha256'].items())
    checks['portable_RMS_reference_corruption_rejection_complete_checkpoint_no_model_load_and_identity_gate']=True
    checks['source_provenance_copies_and_checksums']=True


if __name__ == '__main__':
    main()
