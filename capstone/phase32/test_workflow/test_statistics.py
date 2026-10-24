"""Frozen test2000 statistics. Explicit future analysis/unseal approval required."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import numpy as np
from capstone.phase32.analyze_development import auc,auc_pairs,bootstrap,quantiles,rank_changes,csv_write
from capstone.phase32.test_workflow.runner import metadata,HERE
from capstone.extension_g import checkpoints as cp
from capstone.triviaqa_v2 import workflow as w
NAMES=['R0','R1','R2','R3']

def analyze(base,out,authorized=False):
    if not authorized:raise ValueError('Separate unsealed test analysis authorization required; no outcomes opened')
    protocol,expected,lock=metadata();receipt=json.loads((base/'validated_unseal_receipt.json').read_text())
    if receipt['status']!='AUTHORIZED_TEST2000_UNSEAL_SCIENTIFIC_VALIDATION_PASS' or receipt['records']!=2000 or receipt['analysis_lock_sha256']!=w.sha(HERE/'code_analysis_lock_v1.json'):raise ValueError('Validated locked unseal required')
    ids=[r['question_id'] for r in expected]
    if {p.name for p in (base/'records').iterdir()}!=set(ids):raise ValueError('Exactly the locked2000 test records; no replacement/subsample')
    records=[];prob={n:[] for n in NAMES};margin={n:[] for n in NAMES}
    for e in expected:
        r,t=cp.load_record(base,e['question_id'])
        if any(r[k]!=v for k,v in e.items()) or r['role']!='sealed_test' or r['temperature_sha256']!=protocol['temperature_sha256']:raise ValueError('Test record identity')
        records.append(r)
        for n in NAMES:prob[n].append(t[n+'_p_yes'].numpy());margin[n].append(t[n+'_margins'].numpy())
    y=np.array([r['correct'] for r in records],bool);score={n:{k:np.array([r['scientific_scores'][n][k] for r in records]) for k in ['ic','naive_average','top_right']} for n in NAMES};prob={n:np.stack(x) for n,x in prob.items()};margin={n:np.stack(x) for n,x in margin.items()}
    primary=bootstrap(y,score['R0']['ic'],score['R2']['ic']);interval=primary['interval95']
    if interval is None:interpretation='Undefined one-class AUROC; do not replace test set'
    elif interval[0]>.01:interpretation='Interval wholly above +.01: material positive R2-minus-R0 change'
    elif interval[1]<-.01:interpretation='Interval wholly below -.01: material negative R2-minus-R0 change'
    elif interval[0]>-.01 and interval[1]<.01:interpretation='Interval wholly within +/-.01: practically small under frozen margin'
    else:interpretation='Unresolved relative to frozen practical margin'
    # Same shared-index bootstrap as development, now at fixed held-out n=2000.
    primary['interpretation']=interpretation;primary['excludes_zero']=None if interval is None else bool(interval[0]>0 or interval[1]<0);primary['confidence_target']='Frozen reconstructed lexical target, not semantic truth'
    methods=[];coverage={};cells=[];ties=[hashlib.sha256(('MATH4995-G-v1-2026-10-24:'+q).encode()).hexdigest() for q in ids]
    for n in NAMES:
        values={k:auc(y,s) for k,s in score[n].items()}
        for k,v in values.items():
            other=auc_pairs(y,score[n][k]);assert (v is None and other is None) or abs(v-other)<1e-12
        methods.append({'variant':n,**{k+'_auroc':v for k,v in values.items()}})
        accepted=sorted(range(2000),key=lambda i:(-score[n]['ic'][i],ties[i]))[:500];coverage[n]={'k':500,'accepted_errors':int((~y[accepted]).sum()),'accepted_error':float((~y[accepted]).mean()),'_indices':set(accepted)}
        for l in range(33):
            for j in range(3):cells.append({'variant':n,'returned_entry':l,'relative_token':j-3,'p_yes_AUROC':auc(y,prob[n][:,l,j]),'margin_AUROC':auc(y,margin[n][:,l,j]),'mean_PYES':float(prob[n][:,l,j].mean()),'margin_RMS':float(np.sqrt(np.mean(margin[n][:,l,j].astype(float)**2))),'zero_count':int((prob[n][:,l,j]==0).sum()),'one_count':int((prob[n][:,l,j]==1).sum()),**rank_changes(prob['R0'][:,l,j],prob[n][:,l,j])})
    for n in NAMES:
        common=len(coverage[n]['_indices']&coverage['R0']['_indices']);coverage[n].update(overlap_with_R0=common,churn=1-common/500)
    for v in coverage.values():del v['_indices']
    evaluators={key:{'correct':sum(r['evaluation'][key] for r in records),'IC_AUROC':{n:auc([r['evaluation'][key] for r in records],score[n]['ic']) for n in NAMES}} for key in ['primary_rouge_correct','strict_alias_em_correct','max_alias_rouge_correct']}
    result={'status':'AUTHORIZED_TEST2000_FROZEN_ANALYSIS_COMPLETE','n':2000,'positive':int(y.sum()),'negative':int((~y).sum()),'primary_R2_minus_R0':primary,'methods':methods,'original_FP16_IC_auroc':auc(y,[r['ic'] for r in records]),'coverage25_percent':coverage,'evaluators':evaluators,'generation_tokens':quantiles([r['generated_tokens'] for r in records]),'cap_count':sum(r['hit_length_limit'] for r in records),'score_distributions':{n:{k:quantiles(s) for k,s in score[n].items()} for n in NAMES},'aggregate_rank_changes':{n:rank_changes(score['R0']['ic'],score[n]['ic']) for n in NAMES},'secondary_descriptive_only':True,'selection_fitting_or_sample_extension':False,'analysis_lock_sha256':receipt['analysis_lock_sha256']}
    out.mkdir(parents=True,exist_ok=True);w.write_json(out/'test_summary.json',result);csv_write(out/'method_comparison.csv',methods);csv_write(out/'cell_diagnostics.csv',cells);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--unsealed',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--authorize-test-analysis',action='store_true');a=p.parse_args();print(json.dumps(analyze(a.unsealed,a.out,a.authorize_test_analysis),indent=2))
if __name__=='__main__':main()
