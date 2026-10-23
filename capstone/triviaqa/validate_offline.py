"""Meaningful CPU checks of the proposed baseline; no pretrained model weights."""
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
    rows = w.read_jsonl(HERE/'data/debug20.jsonl')
    checks = {}
    # The official evaluator inserts spaces at punctuation boundaries.
    assert w.normalize_answer('The_Paris—France') == 'paris—france'
    assert w.normalize_answer('The "New_York", City!') == 'new york city'
    gold = {'aliases': ['New York City'], 'normalized_aliases': ['new york city']}
    assert w.label_answer('The New_York City!', gold) == 1
    assert w.label_answer('I think New York City', gold) == 0
    assert w.label_answer('New York City is in the USA', gold) == 0
    checks['strict_official_normalization_alias_match_no_substring'] = True
    fixture = [dict(question_id='a', question='Where, now?', answer={'aliases': ['Here'],
                   'normalized_aliases': ['here'], 'value': 'Here'}),
               dict(question_id='b', question=' WHERE NOW ', answer={'aliases': ['Here'],
                   'normalized_aliases': ['here'], 'value': 'Here'}),
               dict(question_id='a', question='A repeated ID?', answer={'aliases': ['X'],
                   'normalized_aliases': ['x'], 'value': 'X'})]
    small = copy.deepcopy(cfg); small['max_queries'] = 1
    assert len(w.cohort(fixture, small)) == 1
    assert w.cohort(fixture, small)[0]['question_id'] == 'a'
    assert len({r['question_sha256'] for r in rows}) == len({r['question_id'] for r in rows}) == 20
    assert all(r['partition'] == 'debug_only' for r in rows)
    checks['question_and_id_deduplication_and_debug_partition'] = True
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(w.ROOT/'.hf-cache'), local_files_only=True, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    plans = [w.prompts(tokenizer, r['question'], cfg) for r in rows]
    assert all(len(p['selected_positions']) == 3 for p in plans)
    assert all(len(p['assessment_messages']) == len(p['answer_messages']) == 6 for p in plans)
    checks['all_twenty_pinned_tokenizer_prompt_plans_and_two_examples'] = True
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
    records = [{'correct':y, 'top_right':s, 'naive_average':s, 'ic':s} for y,s in [(0,.1),(0,.2),(1,.8),(1,.9)]]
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
    w.write_json(args.out, {'status':'CPU_PILOT_PREPARATION_PASS_ONLY', 'checks':checks,
        'pretrained_triviaqa_inference_executed':False, 'extension_G_implemented':False,
        'untested':'Pretrained greedy generation, full GPU pilot orchestration and actual pilot AUROC remain unexecuted.'})
    print(json.dumps(checks,indent=2))


if __name__ == '__main__':
    main()
