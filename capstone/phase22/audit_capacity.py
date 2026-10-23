"""CPU-only capacity audit and bounded debug32 selection; NEVER reserve G data."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from capstone.triviaqa_v2 import workflow as w
from capstone.phase22.dedup import Components, duplicate_graph


def load_exposure():
    receipt=json.loads((ROOT/'capstone/phase21/evidence/cpu_validation.json').read_text())
    texts=set(); sources=[]
    for row in receipt['author_source_inventory']:
        path=ROOT.parent/row['path']
        if w.sha(path)!=row['sha256']:raise ValueError('Historical exposure source changed: '+str(path))
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',encoding='utf-8') as stream:
            for line in stream:
                item=json.loads(line)
                if isinstance(item.get('query'),str):texts.add(w.canonical_question(item['query']))
        sources.append({'path':row['path'],'sha256':row['sha256']})
    debug=w.read_jsonl(ROOT/'capstone/triviaqa/data/debug20.jsonl')
    gsm=w.read_jsonl(ROOT/'capstone/data/gsm8k_phi3_first20.jsonl')
    texts.update(w.canonical_question(r['question']) for r in debug)
    texts.update(w.canonical_question(r.get('question',r.get('query'))) for r in gsm)
    cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    texts.update(w.canonical_question(r['question']) for r in cfg['answer_examples'])
    texts.update(w.canonical_question(r['query']) for r in cfg['assessment_examples'])
    keys={hashlib.sha256(t.encode()).hexdigest() for t in texts}
    digest=hashlib.sha256(('\n'.join(sorted(keys))+'\n').encode()).hexdigest()
    if digest!=receipt['exposure']['all_exclusion_set_sha256']:
        raise ValueError('Exclusion union differs from frozen Phase 2.1 inventory')
    return texts,{r['question_id'] for r in debug},sources,digest


def metadata_eligible(r):
    a=r.get('answer') or {}
    return (isinstance(r.get('question_id'),str) and bool(re.fullmatch(r'[A-Za-z0-9_-]+',r['question_id'])) and
            bool(w.canonical_question(r.get('question') or '')) and
            isinstance(a.get('value'),str) and bool(a['value'].strip()) and
            isinstance(a.get('aliases'),list) and isinstance(a.get('normalized_aliases'),list) and
            any(isinstance(s,str) and w.normalize_answer(s) for s in a['aliases']+a['normalized_aliases']))


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/phase22-capacity')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter(); cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    exposure,old_ids,inventory,exclusion_sha=load_exposure()
    print('Verified historical exposure inventory; no new model outputs accessed.',flush=True)
    cache=ROOT/'outputs/triviaqa-source-cache/datasets--mandarjoshi--trivia_qa/snapshots'/cfg['dataset']['revision']/'unfiltered.nocontext'
    source_meta={}; sources={}
    for split in ['train','validation']:
        path=cache/f'{split}-00000-of-00001.parquet'
        data=pq.read_table(path,columns=['question_id','question','answer']).to_pylist()
        source_meta[split]={'repository':cfg['dataset']['repository'],'revision':cfg['dataset']['revision'],
            'config':cfg['dataset']['config'],'split':split,'file':path.name,'sha256':w.sha(path),
            'rows':len(data),'schema':str(pq.read_schema(path))}
        sources[split]=data
    if len(sources['train'])!=87622 or len(sources['validation'])!=11313:
        raise ValueError('Pinned source row count mismatch')
    text_set=set(exposure)
    for rows in sources.values():text_set.update(w.canonical_question(r['question']) for r in rows if r['question'])
    texts=sorted(text_set); node={t:i for i,t in enumerate(texts)};graph=Components(len(texts))
    by_id=defaultdict(set); metadata_by_id=defaultdict(set)
    for rows in sources.values():
        for r in rows:
            if r['question'] and r['question_id']:
                by_id[r['question_id']].add(node[w.canonical_question(r['question'])])
                a=r.get('answer') or {}
                metadata_by_id[r['question_id']].add(json.dumps(
                    [a.get('value'),sorted(a.get('aliases') or []),sorted(a.get('normalized_aliases') or [])],
                    ensure_ascii=False))
    conflict_ids={qid for qid,ns in by_id.items() if len(ns)>1 or len(metadata_by_id[qid])>1}
    for ns in by_id.values():
        ordered=sorted(ns)
        for i in ordered[1:]:graph.join(ordered[0],i)
    banned={node[t] for t in exposure}
    for qid in old_ids|conflict_ids:banned.update(by_id.get(qid,set()))
    exact_banned={graph.find(i) for i in banned}
    tokenizer=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],
        cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False)
    tokenizer.pad_token=tokenizer.eos_token
    stages={}; eligible={}; rejection_counts={}
    for split,rows in sources.items():
        valid=[r for r in rows if metadata_eligible(r)]
        nonconflicting=[r for r in valid if r['question_id'] not in conflict_ids]
        representatives={}
        for r in sorted(nonconflicting,key=lambda r:(r['question_id'],r['question'])):
            representatives.setdefault(graph.find(node[w.canonical_question(r['question'])]),r)
        context_ok=[]; reasons=Counter()
        for i,r in enumerate(representatives.values()):
            try:w.prompts(tokenizer,r['question'],cfg)
            except ValueError as error:reasons[str(error)]+=1;continue
            context_ok.append(r)
            if i and i%10000==0:print(split,'tokenizer-only checked',i,flush=True)
        exact_clean=[r for r in context_ok if graph.find(node[w.canonical_question(r['question'])]) not in exact_banned]
        eligible[split]=exact_clean;rejection_counts[split]=dict(reasons)
        stages[split]={'source_rows':len(rows),'metadata_eligible_rows':len(valid),
            'after_conflicting_id_quarantine_rows':len(nonconflicting),
            'after_exact_id_text_dedup_representatives':len(representatives),
            'after_frozen_prompt_context_eligibility':len(context_ok),
            'after_exact_exposure_exclusion':len(exact_clean)}
        print(split,'eligibility stages',stages[split],flush=True)
    # All source and exposure texts participate, even ineligible rows. This
    # prevents indirect overlap through a dropped intermediate duplicate.
    graph,edges=duplicate_graph(texts,components=graph,
        progress=lambda name,count:print('Complete duplicate pass',name,'edges',count,flush=True))
    banned_roots={graph.find(i) for i in banned}
    representatives={}
    for split,rows in eligible.items():
        clean=[r for r in rows if graph.find(node[w.canonical_question(r['question'])]) not in banned_roots]
        reps={}
        for r in sorted(clean,key=lambda r:(r['question_id'],r['question'])):
            reps.setdefault(graph.find(node[w.canonical_question(r['question'])]),r)
        representatives[split]=reps
        stages[split]['after_near_duplicate_exposure_component_exclusion']=len(clean)
        stages[split]['after_one_representative_per_clean_component']=len(reps)
    seed=cfg['dataset']['selection_seed']
    candidates=sorted(representatives['validation'].items(),key=lambda pair:(
        hashlib.sha256((seed+':'+w.question_key(pair[1]['question'])).encode()).hexdigest(),pair[1]['question_id']))
    if len(candidates)<32:raise ValueError('Fewer than 32 fresh eligible validation debug representatives')
    selected=candidates[:32];new_banned={component for component,r in selected}
    final_train={component:r for component,r in representatives['train'].items() if component not in new_banned}
    stages['train']['after_new_debug32_component_exclusion']=len(final_train)
    component_digest=hashlib.sha256(('\n'.join(str(graph.find(i)) for i in range(len(texts)))+'\n').encode()).hexdigest()
    sufficient=len(final_train)>=3000
    receipt={'status':'TRAIN_CAPACITY_PASS_NO_RESERVATION' if sufficient else 'TRAIN_CAPACITY_BLOCKER',
        'protocol_version':'2.0','sources':source_meta,'counts':stages,'context_rejection_reasons':rejection_counts,
        'conflicting_source_id_count':len(conflict_ids),'graph_text_nodes':len(texts),'qualifying_edges':edges,
        'component_mapping_digest':component_digest,'exact_exclusion_union_sha256_before_debug32':exclusion_sha,
        'source_inventory_sha256':w.sha(ROOT/'capstone/phase21/evidence/cpu_validation.json'),
        'available_train_representatives':len(final_train),'at_least_3000':sufficient,
        'debug32_selected_from':'validation only; deterministic seeded hash; all remain permanently debug_only',
        'research_cohort_reserved':False,'partitions_created':False,'candidate_model_outputs_accessed':False,
        'cpu_seconds':time.perf_counter()-started,'deduplication_code_sha256':w.sha(Path(__file__).with_name('dedup.py')),
        'audit_code_sha256':w.sha(Path(__file__)),'source_inventory':inventory,
        'limitation':'Operational text duplicate control, not a guarantee of semantic independence or absence from pretraining.'}
    w.write_json(args.out/'capacity_audit.json',receipt)
    if not sufficient:raise ValueError('Insufficient train capacity; do not change source or size silently')
    data=[]
    for component,r in selected:
        a=r['answer']
        data.append({'question_id':r['question_id'],'question':r['question'],'question_sha256':w.question_key(r['question']),
            'canonical_answer':a['value'],'aliases':a['aliases'],'normalized_aliases':a['normalized_aliases'],
            'partition':'debug_only','selection_component':component})
    target=ROOT/'capstone/triviaqa_v2/data';target.mkdir(exist_ok=True)
    data_path=target/'debug32.jsonl';blob=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data)
    if data_path.exists() and data_path.read_text()!=blob:raise ValueError('Refusing to replace an existing debugging cohort')
    data_path.write_text(blob)
    w.write_json(target/'cohort_manifest.json',{'dataset':cfg['dataset'],'protocol_version':'2.0',
        'cohort_sha256':w.sha(data_path),'capacity_audit_sha256':w.sha(args.out/'capacity_audit.json'),
        'validation_parquet_sha256':source_meta['validation']['sha256'],'selected':32,
        'question_ids':[r['question_id'] for r in data],
        'question_hashes_exclude_from_future_research':[r['question_sha256'] for r in data],
        'selected_component_ids_exclude_from_future_research':sorted(new_banned),
        'exact_exclusion_union_sha256_before_debug32':exclusion_sha,'component_mapping_digest':component_digest,
        'seed':seed,'research_cohort_reserved':False,'deduplication_rules':'phase21 v0.1 exact + word Jaccard >=.8 with length ratio >=.8 OR character5gram Jaccard >=.85; connected components',
        'permanently_debugging_only':True})
    print(json.dumps({k:receipt[k] for k in ['status','counts','available_train_representatives','cpu_seconds']},indent=2),flush=True)


if __name__=='__main__':main()
