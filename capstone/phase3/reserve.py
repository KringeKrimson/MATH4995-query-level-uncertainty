"""One-time label-blind G reservation; sealed content is never printed or committed."""
import hashlib,json,os,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from capstone.phase22.audit_capacity import load_exposure,metadata_eligible
from capstone.phase22.dedup import Components,duplicate_graph
from capstone.triviaqa_v2 import workflow as w
SEED='MATH4995-G-v1-2026-10-24'
STORE=ROOT/'outputs/research-cohort-v1'
MANIFEST=ROOT/'capstone/phase3/cohort_manifest_v1.json'

def blob(rows):return ''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows).encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def preserve(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Refusing to replace reserved data: '+path.name)
    else:
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f:f.write(data)

def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    frozen=json.loads((ROOT/'capstone/phase22/evidence/train_capacity.json').read_text())
    cfg=w.load_config(ROOT/'capstone/triviaqa_v2/protocol.json')
    exposure,oldids,inventory,exclusion=load_exposure()
    assert inventory==frozen['source_inventory'] and exclusion==frozen['exact_exclusion_union_sha256_before_debug32']
    assert w.sha(ROOT/'capstone/phase22/dedup.py')==frozen['deduplication_code_sha256']
    cache=ROOT/'outputs/triviaqa-source-cache/datasets--mandarjoshi--trivia_qa/snapshots'/cfg['dataset']['revision']/'unfiltered.nocontext'
    sources={}
    for split in ['train','validation']:
        p=cache/f'{split}-00000-of-00001.parquet';assert w.sha(p)==frozen['sources'][split]['sha256']
        sources[split]=pq.read_table(p,columns=['question_id','question','answer']).to_pylist()
        assert len(sources[split])==frozen['sources'][split]['rows']
    texts=sorted(exposure|{w.canonical_question(r['question']) for rows in sources.values() for r in rows if r['question']})
    assert len(texts)==frozen['graph_text_nodes']
    node={t:i for i,t in enumerate(texts)};graph=Components(len(texts));byid=defaultdict(set);byidmeta=defaultdict(set)
    for rows in sources.values():
        for r in rows:
            if r['question'] and r['question_id']:
                byid[r['question_id']].add(node[w.canonical_question(r['question'])]);a=r.get('answer') or {}
                byidmeta[r['question_id']].add(json.dumps([a.get('value'),sorted(a.get('aliases') or []),sorted(a.get('normalized_aliases') or [])],ensure_ascii=False))
    conflicts={k for k,v in byid.items() if len(v)>1 or len(byidmeta[k])>1}
    assert len(conflicts)==frozen['conflicting_source_id_count']
    for nodes in byid.values():
        ns=sorted(nodes)
        for n in ns[1:]:graph.join(ns[0],n)
    banned={node[t] for t in exposure}
    for q in oldids|conflicts:banned.update(byid.get(q,set()))
    exactban={graph.find(i) for i in banned};eligible={};counts={}
    tok=AutoTokenizer.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(ROOT/'.hf-cache'),local_files_only=True,trust_remote_code=False);tok.pad_token=tok.eos_token
    for split,rows in sources.items():
        valid=[r for r in rows if metadata_eligible(r)];clean=[r for r in valid if r['question_id'] not in conflicts];reps={}
        for r in sorted(clean,key=lambda r:(r['question_id'],r['question'])):reps.setdefault(graph.find(node[w.canonical_question(r['question'])]),r)
        feasible=[]
        for r in reps.values():
            try:w.prompts(tok,r['question'],cfg)
            except ValueError:continue
            feasible.append(r)
        eligible[split]=[r for r in feasible if graph.find(node[w.canonical_question(r['question'])]) not in exactban]
        counts[split]={'source_rows':len(rows),'metadata_eligible_rows':len(valid),'after_conflicting_id_quarantine_rows':len(clean),'after_exact_id_text_dedup_representatives':len(reps),'after_frozen_prompt_context_eligibility':len(feasible),'after_exact_exposure_exclusion':len(eligible[split])}
        print(split,'metadata/tokenizer stages verified',flush=True)
    graph,edges=duplicate_graph(texts,components=graph)
    mapping=digest(('\n'.join(str(graph.find(i)) for i in range(len(texts)))+'\n').encode())
    assert mapping==frozen['component_mapping_digest'] and edges==frozen['qualifying_edges']
    bannedroots={graph.find(i) for i in banned};reps={}
    for split,rows in eligible.items():
        clean=[r for r in rows if graph.find(node[w.canonical_question(r['question'])]) not in bannedroots];out={}
        for r in sorted(clean,key=lambda r:(r['question_id'],r['question'])):out.setdefault(graph.find(node[w.canonical_question(r['question'])]),r)
        reps[split]=out;counts[split]['after_near_duplicate_exposure_component_exclusion']=len(clean);counts[split]['after_one_representative_per_clean_component']=len(out)
    debug=w.read_jsonl(ROOT/'capstone/triviaqa_v2/data/debug32.jsonl');dm=json.loads((ROOT/'capstone/triviaqa_v2/data/cohort_manifest.json').read_text())
    assert w.sha(ROOT/'capstone/triviaqa_v2/data/debug32.jsonl')==dm['cohort_sha256']
    debugroots={graph.find(node[w.canonical_question(r['question'])]) for r in debug}
    assert sorted(debugroots)==dm['selected_component_ids_exclude_from_future_research']
    pool=[(c,r) for c,r in reps['train'].items() if c not in debugroots]
    counts['train']['after_new_debug32_component_exclusion']=len(pool)
    assert counts==frozen['counts'] and len(pool)==84545
    ordered=sorted(pool,key=lambda cr:(hashlib.sha256((SEED+':'+w.question_key(cr[1]['question'])).encode()).hexdigest(),cr[1]['question_id']))[:3000]
    assert len(ordered)==3000
    STORE.mkdir(parents=True,exist_ok=True);os.chmod(STORE,0o700)
    entries=[];files={};allids=set();allhash=set();allcomp=set()
    for part,lo,hi in [('reference',0,500),('development',500,1000),('sealed_test',1000,3000)]:
        rows=[]
        for component,r in ordered[lo:hi]:
            qh=w.question_key(r['question']);assert component not in bannedroots|debugroots and component not in allcomp and qh not in allhash and r['question_id'] not in allids
            allids.add(r['question_id']);allhash.add(qh);allcomp.add(component)
            meta={'question_id':r['question_id'],'question_sha256':qh,'component_id':component,'partition':part,'source_split':'train'}
            entries.append(meta);row=dict(meta,question=r['question'])
            if part!='reference':
                a=r['answer'];row.update(canonical_answer=a['value'],aliases=a['aliases'],normalized_aliases=a['normalized_aliases'])
            rows.append(row)
        rel='reference/questions.jsonl' if part=='reference' else 'sealed/'+part+'.jsonl'
        data=blob(rows);preserve(STORE/rel,data);files[part]={'relative_path':rel,'sha256':digest(data),'rows':len(rows),'contains_gold_reference_metadata':part!='reference','contains_model_answers_scores_or_correctness':False}
    manifest={'version':'MATH4995-G-cohort-v1','seed':SEED,'partition_rule':'SHA256(seed + colon + canonical_question_hash), source-ID tie; first500 reference,next500 development,next2000 sealed_test','source':dict(frozen['sources']['train']),'graph_universe':'pinned train + validation + frozen historical exposures; unchanged from Phase2.2','component_mapping_digest':mapping,'capacity_receipt_sha256':w.sha(ROOT/'capstone/phase22/evidence/train_capacity.json'),'historical_inventory_sha256':w.sha(ROOT/'capstone/phase21/evidence/cpu_validation.json'),'debug32_manifest_sha256':w.sha(ROOT/'capstone/triviaqa_v2/data/cohort_manifest.json'),'counts':counts,'qualifying_edges':edges,'deduplication_code_sha256':frozen['deduplication_code_sha256'],'reservation_code_sha256':w.sha(Path(__file__)),'partitions':files,'assignments':entries,'integrity':{'unique_ids':len(allids),'unique_hashes':len(allhash),'unique_components':len(allcomp),'partition_intersections':0,'exposure_component_intersections':0,'debug_component_intersections':0,'reference_contains_gold_metadata':False,'model_outputs_accessed':False,'test_outcomes_exist':False},'seal':'Procedural access restriction, not cryptographic secrecy of public TriviaQA; raw development/test rows local ignored outputs only; no test outcome inspection authorized.'}
    preserve(MANIFEST,json.dumps(manifest,indent=2,ensure_ascii=False).encode()+b'\n')
    receipt={'status':'RESERVATION_INTEGRITY_PASS','manifest_sha256':w.sha(MANIFEST),'partition_counts':{k:v['rows'] for k,v in files.items()},'integrity':manifest['integrity'],'recomputed_capacity_matches_all_phase22_counts':True,'source_and_exposure_hashes_verified':True,'partition_data_hashes':{k:v['sha256'] for k,v in files.items()},'gpu_executed':False}
    w.write_json(ROOT/'capstone/phase3/evidence/reservation_validation.json',receipt);print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
