"""CPU-only independent download audit and clearly separate evaluator diagnostics."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workflow as w


def wilson(correct, count):
    z = 1.959963984540054
    p = correct/count
    center = (p+z*z/(2*count))/(1+z*z/count)
    radius = z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/(1+z*z/count)
    return [center-radius, center+radius]


def rank_auc(labels, scores):
    ordered = sorted(zip(scores, labels))
    rank_sum = 0.0
    start = 0
    while start < len(ordered):
        end = start+1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        rank_sum += sum(y for _,y in ordered[start:end])*(start+1+end)/2
        start = end
    n1 = sum(labels); n0 = len(labels)-n1
    return (rank_sum-n1*(n1+1)/2)/(n1*n0) if n1 and n0 else None


def independent_rouge(reference, answer):
    a,b = [re.findall(r'[a-z0-9]+', s.lower()) for s in [reference,answer]]
    if not a or not b:
        return 0.0
    previous = [0]*(len(b)+1)
    for x in a:
        current = [0]
        for j,y in enumerate(b):
            current.append(previous[j]+1 if x == y else max(previous[j+1],current[-1]))
        previous = current
    return 2*previous[-1]/(len(a)+len(b))


def main():
    import torch
    from safetensors.torch import load_file
    from rouge_score.rouge_scorer import RougeScorer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args(); base=args.base; args.out.mkdir(parents=True,exist_ok=True)
    cfg = w.load_config(base/'protocol.json')
    expected = w.read_jsonl(w.HERE/'data/debug20.jsonl')
    manifest=json.loads((base/'manifest.json').read_text())
    assert manifest['identity']['config'] == cfg
    assert manifest['identity']['cohort_sha256'] == w.sha(w.HERE/'data/debug20.jsonl')
    assert manifest['git_commit'] == '8336a91175e76c2546afc99b563d0d93151d2fd4'
    assert len(manifest['sessions'])==1 and manifest['sessions'][0]['model_allocations']==1
    assert manifest['sessions'][0]['pending']==20 and 'T4' in manifest['sessions'][0]['gpu']
    assert len(list((base/'records').glob('*.json')))==20
    execution=json.loads((base/'execution_status.json').read_text())
    assert execution['status']=='BASELINE_PILOT_COMPLETE_REVIEW_REQUIRED' and execution['records']==20
    assert execution['extension_variants_executed']==[]
    source=json.loads((base/'provenance/source_manifest.json').read_text())
    assert source['checkout_commit']==manifest['git_commit'] and source['working_tree_status']==''
    for path,digest in source['files_sha256'].items():
        assert w.sha(base/'provenance/source'/path)==digest
    for path,digest in manifest['identity']['source_sha256'].items():
        assert w.sha(w.ROOT/path)==digest
    for path in ['workflow.py','protocol.json','data/debug20.jsonl','data/cohort_manifest.json']:
        assert (base/'provenance/pilot_source/capstone/triviaqa'/path).read_bytes()==(w.HERE/path).read_bytes()
    context=json.loads((base/'provenance/readout_context/context.json').read_text())
    assert w.sha(base/'provenance/readout_context/weights.safetensors')==context['weights_sha256']
    assert context['model_revision']==cfg['model_revision'] and context['yes_no_token_ids']==[3869,1939]
    assert context['hidden_size']==3072 and context['num_hidden_layers']==32
    weights=load_file(str(base/'provenance/readout_context/weights.safetensors'))
    assert all(torch.isfinite(t).all() for t in weights.values())
    prior=w.ROOT/'outputs/kaggle-execution-2026-10-23/gpu-version-361482198/math4995/provenance/readout_context/context.json'
    assert context['weights_sha256']==json.loads(prior.read_text())['weights_sha256']
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],
        cache_dir=str(w.ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False)
    tokenizer.pad_token=tokenizer.eos_token
    scorer=RougeScorer(['rougeL'],use_stemmer=False)
    records=[]; table=[]; maximum_ic_error=0; maximum_probability_error=0
    rms_portability=[]
    for row in expected:
        stem=base/'records'/row['question_id']; record=w.valid_saved(stem)
        assert all(record[key]==row[key] for key in row)
        assert record['question_sha256']==w.question_key(record['question'])
        plan=w.prompts(tokenizer,row['question'],cfg)
        assert all(record[key]==value for key,value in plan.items())
        assert tokenizer.decode(record['generated_token_ids'],skip_special_tokens=True).strip()==record['generated_answer']
        assert record['correct']==w.label_answer(record['generated_answer'],row)
        tensors=torch.load(stem.with_suffix('.pt'),map_location='cpu',weights_only=True)
        assert tensors['hidden_selected'].dtype==tensors['yes_no_logits_selected'].dtype==torch.float16
        # FP32 reductions need not be bitwise equal on Kaggle x86 and this Mac.
        # Check the stored diagnostics against an independent FP64 reference;
        # leave every on-disk tensor and scientific score unchanged.
        states=tensors['hidden_selected']
        ms64=states.double().square().mean(-1)
        rms64=(ms64+context['rms_norm_eps']).sqrt()
        ms32=states.float().square().mean(-1)
        rms32=(ms32+context['rms_norm_eps']).sqrt()
        diagnostics={}
        for name,reference,replay in [('selected_state_mean_square_fp32',ms64,ms32),
                                     ('selected_state_rms_with_epsilon_fp32',rms64,rms32)]:
            stored=tensors[name]
            assert torch.isfinite(stored).all()
            assert torch.allclose(stored.double(),reference,rtol=1e-6,atol=1e-7)
            diagnostics[name]={'bitwise_cpu_replay_equal':torch.equal(stored,replay),
                'max_relative_vs_fp64':((stored.double()-reference).abs()/reference.abs().clamp_min(1e-30)).max().item(),
                'max_relative_vs_mac_fp32':((stored-replay).abs()/replay.abs().clamp_min(1e-30)).max().item()}
        rms_portability.append({'question_id':row['question_id'],**diagnostics})
        # Exercise all remaining original strict artifact checks, with only the
        # independently verified RMS summaries represented in local arithmetic.
        local_diagnostics=dict(tensors,selected_state_mean_square_fp32=ms32,
                               selected_state_rms_with_epsilon_fp32=rms32)
        w.validate_record(record,local_diagnostics,context['rms_norm_eps'])
        maximum_ic_error=max(maximum_ic_error,abs(record['ic']-record['reconstructed_ic']))
        probability=torch.softmax(tensors['yes_no_logits_selected'],dim=-1)[:,:,0]
        maximum_probability_error=max(maximum_probability_error,
            (probability.double()-tensors['p_yes_layer_selected']).abs().max().item())
        assert record['generation_seconds']>0 and record['peak_cuda_allocated_bytes']>0
        answer=record['generated_answer']; canonical=row['canonical_answer']
        aliases=sorted(set(row['aliases']+row['normalized_aliases']+[canonical]))
        scores={ref:scorer.score(ref,answer)['rougeL'].fmeasure for ref in aliases}
        assert all(abs(value-independent_rouge(ref,answer))<=1e-12 for ref,value in scores.items())
        canonical_score=scores[canonical]; best=max(scores,key=scores.get); maximum=scores[best]
        table.append({'question_id':row['question_id'],'question':row['question'],
            'generated_answer':answer,'canonical_answer':canonical,
            'official_aliases':json.dumps(row['aliases'],ensure_ascii=False),
            'strict_em_label':record['correct'],'rougeL_f1_canonical':canonical_score,
            'rougeL_canonical_proxy_label':int(canonical_score>.3),
            'rougeL_f1_max_alias':maximum,'rougeL_best_alias':best,
            'rougeL_max_alias_proxy_label':int(maximum>.3),
            'em_vs_canonical_disagreement':record['correct']!=int(canonical_score>.3),
            'em_vs_max_alias_disagreement':record['correct']!=int(maximum>.3),
            'top_right':record['top_right'],'naive_average':record['naive_average'],'ic':record['ic'],
            'hit_length_limit':record['hit_length_limit']})
        records.append(record)
    saved=json.loads((base/'analysis.json').read_text()); reproduced=w.metrics(records,cfg)
    assert saved==reproduced
    for name,value in saved['auroc'].items():
        assert rank_auc([r['correct'] for r in records],[r[name] for r in records])==value
    evaluators={}
    for title,column in [('strict_official_alias_em','strict_em_label'),
                         ('rougeL_canonical_f1_gt_0_3_PROXY','rougeL_canonical_proxy_label'),
                         ('rougeL_max_official_alias_f1_gt_0_3_PROXY','rougeL_max_alias_proxy_label')]:
        altered=[dict(record,correct=row[column]) for record,row in zip(records,table)]
        result=w.metrics(altered,cfg); result['accuracy_95_wilson_interval']=wilson(result['correct'],20)
        evaluators[title]=result
    with (args.out/'evaluator_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    result={'status':'PRETRAINED_TRIVIAQA_DEBUG20_INDEPENDENT_AUDIT_PASS',
        'pretrained_pilot_runs':1,'n':20,'manifest':manifest,'execution':execution,
        'tensor_shapes':{'states':[33,1,3,3072],'yes_no_logits':[33,3,2],'probabilities':[33,3]},
        'maximum_ic_reconstruction_error':maximum_ic_error,
        'maximum_saved_logit_cpu_softmax_difference':maximum_probability_error,
        'rms_diagnostic_portability':{'warning':'Original bitwise FP32 RMS replay differs across CPU architectures; no score/tensor was changed.',
            'independent_reference':'FP64 mean square and sqrt(mean square + pinned epsilon)',
            'rtol':1e-6,'atol':1e-7,'per_record':rms_portability},
        'readout_context_identical_to_passed_smoke':True,
        'full_prompts_and_generation_ids_reconstructed':True,
        'primary_statistics_identical_to_kaggle':True,
        'evaluators':evaluators,
        'analysis_library_versions':{name:importlib.metadata.version(name) for name in ['torch','numpy','rouge-score','nltk']},
        'canonical_proxy_disagreement_ids':[r['question_id'] for r in table if r['em_vs_canonical_disagreement']],
        'max_alias_proxy_disagreement_ids':[r['question_id'] for r in table if r['em_vs_max_alias_disagreement']],
        'evaluator_definition':{'rouge_score_version':importlib.metadata.version('rouge-score'),
            'rouge_type':'rougeL F1','use_stemmer':False,'threshold':'strictly > 0.3',
            'answer_scope':'entire frozen decoded answer',
            'references':'canonical official value and, separately, maximum over original/normalized official aliases',
            'historical_authors_evaluator_reproduced':False},
        'extension_G_executed':False,
        'limitation':'Exploratory debugging sample; Wilson assumes independent questions and AUROC bootstrap conditions on observed class counts. No held-out/generalization or Table 1 reproduction claim.'}
    w.write_json(args.out/'independent_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['manifest','evaluators']},indent=2))
    print(json.dumps(evaluators,indent=2))


if __name__=='__main__':
    main()
