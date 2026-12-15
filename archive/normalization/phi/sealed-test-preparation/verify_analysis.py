"""Independent CSV-only AUROC and pair-matrix bootstrap replay; no raw/test input."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np

def pair_auc(labels,scores):
    y=np.asarray(labels,dtype=bool);a=np.asarray(scores)[y];b=np.asarray(scores)[~y]
    return None if not len(a) or not len(b) else float(np.mean((a[:,None]>b[None,:])+0.5*(a[:,None]==b[None,:])))

def pair_bootstrap(labels,a,b,replicates=10000):
    y=np.asarray(labels,dtype=bool);pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
    if not len(pos) or not len(neg):return None
    def wins(s):
        s=np.asarray(s);x=s[pos,None];z=s[None,neg];return (x>z).astype(float)+.5*(x==z)
    delta=wins(b)-wins(a);rng=np.random.Generator(np.random.PCG64(4995));values=[]
    for start in range(0,replicates,200):
        size=min(200,replicates-start);pc=np.empty((size,len(pos)));nc=np.empty((size,len(neg)))
        for i in range(size):
            pc[i]=np.bincount(rng.choice(len(pos),len(pos),replace=True),minlength=len(pos));nc[i]=np.bincount(rng.choice(len(neg),len(neg),replace=True),minlength=len(neg))
        values.extend(np.einsum('bi,ij,bj->b',pc,delta,nc,optimize=True)/(len(pos)*len(neg)))
    return np.quantile(values,[.025,.975]).tolist()

def main():
    p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,required=True);args=p.parse_args();base=args.analysis
    summary=json.loads((base/'summary.json').read_text());rows=list(csv.DictReader((base/'per_example.csv').open()));assert len(rows)==500 and len({r['question_id'] for r in rows})==500
    y=np.array([int(r['primary_correct']) for r in rows],dtype=bool)
    for row in summary['methods']:
        for key in ['ic','naive_average','top_right']:
            value=pair_auc(y,[float(r[row['variant']+'_'+key]) for r in rows]);saved=row[key+'_auroc'];assert (value is None and saved is None) or abs(value-saved)<1e-12
    original=pair_auc(y,[float(r['original_FP16_IC']) for r in rows]);assert original==summary['original_FP16_IC_auroc']
    interval=pair_bootstrap(y,[float(r['R0_ic']) for r in rows],[float(r['R2_ic']) for r in rows]);saved=summary['primary_R2_minus_R0']['interval95']
    assert (interval is None and saved is None) or np.allclose(interval,saved,rtol=0,atol=1e-12)
    report={'status':'INDEPENDENT_SAVED_ANALYSIS_REPLAY_PASS','records':500,'all_four_IC_naive_topright_AUROCs_reproduced_pairwise':True,'original_FP16_AUROC_reproduced':True,'exploratory_paired_bootstrap_interval_reproduced_pair_matrix_and_class_counts':True,'test_input_read':False,'fitting_or_tuning':False}
    (base/'analysis_replay.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
