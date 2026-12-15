"""One-time Qwen metadata/tokenizer-only reservation; never reads model outcomes."""
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from capstone.phase4b import adapter as a
from capstone.phase22.audit_capacity import load_exposure, metadata_eligible
from capstone.phase22.dedup import Components, duplicate_graph
from capstone.triviaqa_v2.workflow import canonical_question, question_key

STORE=ROOT/'outputs/qwen-cohort-v1'
SEED='MATH4995-QWEN-R0R2-v1-2026-10-26'


def preserve(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=raw: raise ValueError('Refusing to replace reservation')
        return
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'wb') as f:f.write(raw)


def main():
    import pyarrow.parquet as pq
    started=time.perf_counter(); cfg=a.config()
    if (a.HERE/'cohort_manifest_v1.json').exists(): raise ValueError('Cohort already reserved; use read-only verifier')
    frozen=json.loads((ROOT/'capstone/phase22/evidence/train_capacity.json').read_text())
    exposure,oldids,inventory,exclusion=load_exposure()
    assert inventory==frozen['source_inventory'] and exclusion==frozen['exact_exclusion_union_sha256_before_debug32']
    assert a.sha(ROOT/'capstone/phase22/dedup.py')==frozen['deduplication_code_sha256']
    assert a.sha(ROOT/'capstone/phase21/evidence/cpu_validation.json')==frozen['source_inventory_sha256']
    for name,expected in cfg['model']['metadata_sha256'].items(): assert a.sha(a.METADATA/name)==expected
    source={}; sources={}; base=ROOT/'outputs/triviaqa-source-cache/datasets--mandarjoshi--trivia_qa/snapshots'/cfg['cohort']['revision']/'unfiltered.nocontext'
    for split in ['train','validation']:
        p=base/f'{split}-00000-of-00001.parquet'; assert a.sha(p)==frozen['sources'][split]['sha256']
        sources[split]=pq.read_table(p,columns=['question_id','question','question_source','answer']).to_pylist()
        assert len(sources[split])==frozen['sources'][split]['rows']; source[split]=dict(frozen['sources'][split])
    texts=sorted(exposure|{canonical_question(r['question']) for rows in sources.values() for r in rows if r['question']})
    assert len(texts)==frozen['graph_text_nodes']; node={s:i for i,s in enumerate(texts)}
    graph=Components(len(texts)); byid=defaultdict(set); metadata=defaultdict(set)
    for rows in sources.values():
        for r in rows:
            if r['question'] and r['question_id']:
                byid[r['question_id']].add(node[canonical_question(r['question'])]); gold=r['answer'] or {}
                metadata[r['question_id']].add(json.dumps([gold.get('value'),sorted(gold.get('aliases') or []),sorted(gold.get('normalized_aliases') or [])],ensure_ascii=False))
    conflicts={k for k,v in byid.items() if len(v)>1 or len(metadata[k])>1}; assert len(conflicts)==0
    for ns in byid.values():
        ns=sorted(ns)
        for i in ns[1:]: graph.join(ns[0],i)
    graph,edges=duplicate_graph(texts,graph,progress=lambda k,n:print('Frozen graph',k,n,flush=True))
    mapping=hashlib.sha256(('\n'.join(str(graph.find(i)) for i in range(len(texts)))+'\n').encode()).hexdigest()
    assert mapping==frozen['component_mapping_digest'] and edges==frozen['qualifying_edges']
    historical={node[t] for t in exposure}
    for q in oldids|conflicts: historical.update(byid.get(q,set()))
    dm=ROOT/'capstone/triviaqa_v2/data/cohort_manifest.json'; debug_manifest=json.loads(dm.read_text())
    debugfile=ROOT/'capstone/triviaqa_v2/data/debug32.jsonl'; assert a.sha(debugfile)==debug_manifest['cohort_sha256']
    debugrows=a.read_jsonl(debugfile); debugnodes={node[canonical_question(r['question'])] for r in debugrows}
    assert sorted({graph.find(n) for n in debugnodes})==debug_manifest['selected_component_ids_exclude_from_future_research']
    phi_path=ROOT/'capstone/phase3/cohort_manifest_v1.json'; assert a.sha(phi_path)==cfg['cohort']['phi_manifest_sha256']
    phi=json.loads(phi_path.read_text()); train_byid={r['question_id']:r for r in sources['train']}
    phinodes=set()
    for e in phi['assignments']:
        r=train_byid[e['question_id']]; assert question_key(r['question'])==e['question_sha256']
        i=node[canonical_question(r['question'])]; assert graph.find(i)==e['component_id']; phinodes.add(i)
    assert len(phinodes)==3000
    fixtures=json.loads((ROOT/'capstone/phase4a/evidence/qwen_prompt_fixtures.json').read_text())
    extra=sorted({canonical_question(r['question']) for r in fixtures}-set(texts))
    oldsize=len(texts)
    for text in extra: node[text]=len(texts); texts.append(text)
    graph.parent.extend(range(oldsize,len(texts))); graph.size.extend([1]*len(extra))
    if extra: graph,newedges=duplicate_graph(texts,graph,progress=lambda k,n:print('Extended graph',k,n,flush=True))
    else: newedges=edges
    groups={'historical':historical,'debug32':debugnodes,'Phi3000':phinodes,'public_CPU_fixtures':{node[canonical_question(r['question'])] for r in fixtures}}
    banned_groups={k:{graph.find(i) for i in v} for k,v in groups.items()}
    counts={'source_rows':len(sources['train'])}; rejection=Counter()
    valid=[r for r in sources['train'] if metadata_eligible(r)]; counts['metadata_eligible']=len(valid)
    valid=[r for r in valid if r['question_id'] not in conflicts]; counts['after_conflicting_ID_quarantine']=len(valid)
    exact={}
    for r in sorted(valid,key=lambda r:(r['question_id'],r['question'])): exact.setdefault(canonical_question(r['question']),r)
    counts['after_exact_text_representatives']=len(exact)
    tok=a.tokenizer(); eligible=[]; plans={}
    for i,r in enumerate(exact.values()):
        try: plan=a.prompts(tok,r['question'])
        except ValueError as e: rejection[str(e)]+=1; continue
        eligible.append(r)
        # Store only compact label-free plan metadata, not every full prompt in memory.
        plans[r['question_id']]={'plan_sha256':a.plan_hash(plan),'answer_tokens':len(plan['answer_input_ids']),
            'assessment_tokens':len(plan['assessment_input_ids']),'selected_positions':plan['selected_positions'],
            'selected_token_ids':plan['selected_token_ids']}
        if i and i%10000==0: print('Qwen tokenizer-only eligible stage',i,flush=True)
    counts['after_Qwen_tokenizer_eligibility']=len(eligible)
    excluded=set()
    for name,roots in banned_groups.items():
        excluded |= roots
        eligible=[r for r in eligible if graph.find(node[canonical_question(r['question'])]) not in excluded]
        counts['after_'+name+'_component_exclusion']=len(eligible)
    reps={}
    for r in sorted(eligible,key=lambda r:(r['question_id'],r['question'])):
        reps.setdefault(graph.find(node[canonical_question(r['question'])]),r)
    counts['one_representative_per_clean_component']=len(reps)
    if len(reps)<2100: raise ValueError('Insufficient2100 capacity; no silent split/size change')
    ordered=sorted(reps.items(),key=lambda cr:(hashlib.sha256((SEED+':'+question_key(cr[1]['question'])).encode()).hexdigest(),cr[1]['question_id']))[:2100]
    STORE.mkdir(parents=True,exist_ok=True);STORE.chmod(0o700)
    assignments=[]; partitions={}; allids=set(); allhash=set(); allcomp=set()
    for part,lo,hi in [('development',0,100),('sealed_test',100,2100)]:
        rows=[]
        for component,r in ordered[lo:hi]:
            assert component not in excluded and component not in allcomp and r['question_id'] not in allids
            qh=question_key(r['question']); assert qh not in allhash
            allcomp.add(component);allhash.add(qh);allids.add(r['question_id'])
            e=dict(question_id=r['question_id'],question_sha256=qh,component_id=component,partition=part,source_split='train',**plans[r['question_id']])
            assignments.append(e); gold=r['answer']
            rows.append(dict(e,question=r['question'],canonical_answer=gold['value'],aliases=gold['aliases'],normalized_aliases=gold['normalized_aliases']))
        rel='development/questions.jsonl' if part=='development' else 'sealed/test2000.jsonl'
        raw=b''.join(a.canonical(r)+b'\n' for r in rows);preserve(STORE/rel,raw)
        os.chmod((STORE/rel).parent,0o700)
        partitions[part]={'rows':len(rows),'relative_path':rel,'sha256':hashlib.sha256(raw).hexdigest(),'model_outcomes_exist':False}
    def population(rows):
        return {'question_source_counts':dict(Counter(r.get('question_source') or 'unknown' for r in rows)),
                'question_character_length_quantiles':__import__('numpy').quantile([len(r['question']) for r in rows],[0,.25,.5,.75,1]).tolist()}
    intersections={name:{'components':len(allcomp&roots),'IDs':len(allids&{qid for qid,ns in byid.items() if any(graph.find(i) in roots for i in ns)}),'canonical_hashes':len(allhash&{hashlib.sha256(texts[i].encode()).hexdigest() for i in nodes})} for name,roots in banned_groups.items() for nodes in [groups[name]]}
    assert all(not any(x.values()) for x in intersections.values())
    extended_mapping=hashlib.sha256(('\n'.join(str(graph.find(i)) for i in range(len(texts)))+'\n').encode()).hexdigest()
    manifest=dict(version='MATH4995-QWEN-cohort-v1',seed=SEED,partition_rule=cfg['cohort']['selection'],
        source=source,counts=counts,rejection_reasons=dict(rejection),
        frozen_graph_mapping_sha256=mapping,extended_graph_mapping_sha256=extended_mapping,
        graph_nodes=len(texts),new_fixture_nodes=len(extra),qualifying_edges=newedges,
        source_inventory=inventory,exclusion_union_sha256=exclusion,
        exclusion_inventory_sha256={str(p.relative_to(ROOT)):a.sha(p) for p in [ROOT/'capstone/phase21/evidence/cpu_validation.json',dm,debugfile,phi_path,ROOT/'capstone/phase4a/evidence/qwen_prompt_fixtures.json',ROOT/'capstone/triviaqa/data/debug20.jsonl',ROOT/'capstone/data/gsm8k_phi3_first20.jsonl',ROOT/'capstone/triviaqa_v2/protocol.json']},
        protocol_sha256=a.sha(a.HERE/'protocol_v1.json'),reservation_code_sha256=a.sha(Path(__file__)),
        partitions=partitions,assignments=assignments,
        intersections={'development_test_IDs':0,'development_test_hashes':0,'development_test_components':0,'reserved_vs_exposure_groups':intersections},
        distributions={'eligible_pool':population(list(reps.values())),'reserved2100':population([r for _,r in ordered]),'selection_changed_for_distribution':False},
        model_outputs_accessed=False,pretrained_inference=False,seal='private local procedural reservation; public gold references, no model outcomes')
    preserve(a.HERE/'cohort_manifest_v1.json',json.dumps(manifest,indent=2).encode()+b'\n')
    # Private metadata supports independent deterministic-selection verification, no answers/outcomes.
    pool=[dict(question_id=r['question_id'],question_sha256=question_key(r['question']),component_id=c) for c,r in reps.items()]
    preserve(STORE/'eligible_pool_metadata.json',a.canonical(pool))
    receipt=dict(status='QWEN_RESERVATION_PASS',manifest_sha256=a.sha(a.HERE/'cohort_manifest_v1.json'),counts=counts,
        rejected=dict(rejection),partition_counts={k:v['rows'] for k,v in partitions.items()},intersections=manifest['intersections'],
        seconds=time.perf_counter()-started,source_and_exposure_inventory_reverified=True,model_outcomes_accessed=False)
    a.write_json(a.HERE/'evidence/reservation.json',receipt);print(json.dumps(receipt,indent=2))


if __name__=='__main__': main()
