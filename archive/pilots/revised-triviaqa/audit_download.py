"""Independent CPU review of one downloaded D1/D2 debug32 run; no inference."""
import argparse
import csv
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from capstone.triviaqa_v2 import workflow as w
from capstone.triviaqa.audit_pilot import independent_rouge, rank_auc


def main():
    import torch
    from transformers import AutoTokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();base=args.base;args.out.mkdir(parents=True,exist_ok=True)
    if args.out.resolve().is_relative_to(base.resolve()):raise ValueError('Keep raw downloaded outputs immutable')
    before={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}
    cfg=w.load_config(w.HERE/'protocol.json');rows=w.read_jsonl(w.HERE/'data/debug32.jsonl')
    manifest=json.loads((base/'manifest.json').read_text())
    status=json.loads((base/'execution_status.json').read_text())
    assert status['records']==32 and status['extension_variants_executed']==[]
    assert status['status']=='BASELINE_PILOT_COMPLETE_REVIEW_REQUIRED'
    assert len(manifest['sessions'])==1 and manifest['sessions'][0]['model_allocations']==1
    assert manifest['sessions'][0]['pending']==32 and 'T4' in manifest['sessions'][0]['gpu']
    expected=w.identity(cfg,w.HERE/'data/debug32.jsonl')
    for key in ['config','cohort_sha256','cohort_manifest_sha256','source_sha256','evaluator_identity']:
        assert manifest['identity'][key]==expected[key],key
    assert len(list((base/'records').glob('*.json')))==len(list((base/'records').glob('*.pt')))==32
    provenance=json.loads((base/'provenance/source_manifest.json').read_text())
    assert provenance['checkout_commit']==manifest['git_commit'] and provenance['working_tree_status']==''
    assert 'debug32' in provenance['role']
    for path,digest in provenance['files_sha256'].items():assert w.sha(base/'provenance/source'/path)==digest
    context=json.loads((base/'provenance/readout_context/context.json').read_text())
    assert w.sha(base/'provenance/readout_context/weights.safetensors')==context['weights_sha256']
    assert context['model_revision']==cfg['model_revision'] and context['yes_no_token_ids']==[3869,1939]
    assert context['hidden_size']==3072 and context['num_hidden_layers']==32 and context['rms_norm_eps']==1e-5
    versions=manifest['identity']['versions']
    assert versions['torch']=='2.6.0+cu124' and versions['transformers']=='4.49.0' and versions['numpy']=='1.26.4'
    assert versions['rouge-score']=='0.1.2' and versions['nltk']=='3.10.4'
    assert manifest['identity']['python'].startswith('3.11.13')
    assert json.loads((base/'provenance/runtime.json').read_text())['cuda_visible_devices']=='0'
    prior=ROOT/'outputs/triviaqa-pilot-execution-2026-10-23/gpu-version-361508749/triviaqa-debug20/provenance/readout_context/context.json'
    assert context['weights_sha256']==json.loads(prior.read_text())['weights_sha256']
    tokenizer=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],
        cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False)
    tokenizer.pad_token=tokenizer.eos_token
    records=[];table=[];max_ic=0;max_prob=0;max_rms_relative=0
    for row in rows:
        stem=base/'records'/row['question_id'];record=w.valid_saved(stem)
        tensors=torch.load(stem.with_suffix('.pt'),map_location='cpu',weights_only=True)
        plan=w.prompts(tokenizer,row['question'],cfg)
        w.validate_complete_record(row,record,tensors,cfg,plan)
        assert tokenizer.decode(record['generated_token_ids'],skip_special_tokens=True).strip()==record['generated_answer']
        e=record['evaluation'];answer=record['generated_answer']
        aliases=sorted(set([row['canonical_answer']]+row['aliases']+row['normalized_aliases']))
        assert abs(e['canonical_rougeL_f1']-independent_rouge(row['canonical_answer'],answer))<=1e-12
        assert abs(e['max_alias_rougeL_f1']-max(independent_rouge(a,answer) for a in aliases))<=1e-12
        assert e['strict_alias_em_correct']==w.legacy.label_answer(answer,row)
        pred=w.normalize_answer(answer).split()
        overlaps=[]
        for alias in aliases:
            ref=w.normalize_answer(alias).split()
            overlap=sum(min(pred.count(t),ref.count(t)) for t in set(pred+ref))
            overlaps.append(2*overlap/(len(pred)+len(ref)) if overlap else 0.0)
        assert abs(e['max_alias_token_f1']-max(overlaps))<=1e-12
        max_ic=max(max_ic,abs(record['ic']-record['reconstructed_ic']))
        max_prob=max(max_prob,(torch.softmax(tensors['yes_no_logits_selected'],dim=-1)[:,:,0].double()-tensors['p_yes_layer_selected']).abs().max().item())
        ms=tensors['hidden_selected'].double().square().mean(-1)
        for key,ref in [('selected_state_mean_square_fp32',ms),('selected_state_rms_with_epsilon_fp32',(ms+1e-5).sqrt())]:
            max_rms_relative=max(max_rms_relative,((tensors[key].double()-ref).abs()/ref.abs().clamp_min(1e-30)).max().item())
        assert record['generation_seconds']>0 and record['scoring_seconds']>0 and record['peak_cuda_allocated_bytes']>0
        table.append({'question_id':row['question_id'],'question':row['question'],
            'canonical_answer':row['canonical_answer'],'aliases':json.dumps(row['aliases'],ensure_ascii=False),
            'generated_answer':answer,**e,'generated_tokens':record['generated_tokens'],
            'hit_length_limit':record['hit_length_limit'],'stop_reason':record['stop_reason'],
            'top_right':record['top_right'],'naive_average':record['naive_average'],'ic':record['ic']})
        records.append(record)
    summary=w.metrics(records,cfg)
    assert summary==json.loads((base/'analysis.json').read_text())
    for label,name in [('primary_rouge_correct','primary_canonical_rouge'),('strict_alias_em_correct','strict_alias_em'),('max_alias_rouge_correct','maximum_alias_rouge')]:
        for score in ['top_right','naive_average','ic']:
            assert rank_auc([r['evaluation'][label] for r in records],[r[score] for r in records])==summary['evaluators'][name]['auroc'][score]
    after={str(p.relative_to(base)):w.sha(p) for p in base.rglob('*') if p.is_file()}
    assert before==after
    result={'status':'PRETRAINED_D1_D2_DEBUG32_INDEPENDENT_AUDIT_PASS','n':32,
        'manifest':manifest,'summary':summary,'max_ic_reconstruction_error':max_ic,
        'max_saved_logit_CPU_probability_error':max_prob,'max_RMS_relative_vs_FP64':max_rms_relative,
        'raw_download_unchanged':True,'original_20_not_rerun':True,
        'research_cohort_reserved':False,'extension_G_executed':False}
    w.write_json(args.out/'independent_audit.json',result)
    with (args.out/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    escape=lambda x:html.escape(str(x))
    body=''.join('<tr>'+''.join('<td>'+escape(r[k])+'</td>' for k in ['question_id','question','canonical_answer','generated_answer','primary_rouge_correct','strict_alias_em_correct','max_alias_rouge_correct','max_alias_token_f1','ic','generated_tokens','hit_length_limit'])+'</tr>' for r in table)
    page='<!doctype html><meta charset="utf-8"><title>MATH4995 approved debug32 results</title><style>body{font:15px system-ui;margin:2em}table{border-collapse:collapse}td,th{padding:.5em;border:1px solid #bbb;vertical-align:top}pre{white-space:pre-wrap}</style><h1>MATH4995: actual approved D1/D2 debug32</h1><p>Independent CPU audit PASS. Exploratory debugging only; no held-out or Extension G claim.</p><pre>'+escape(json.dumps(summary,indent=2))+'</pre><table><tr>'+''.join('<th>'+escape(s)+'</th>' for s in ['ID','Question','Canonical reference','Full answer','Primary ROUGE','Strict EM','Max-alias ROUGE','Token F1','IC','Tokens','Cap'])+'</tr>'+body+'</table>'
    (args.out/'analysis.html').write_text(page)
    print(json.dumps({k:v for k,v in result.items() if k not in ['manifest','summary']},indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
