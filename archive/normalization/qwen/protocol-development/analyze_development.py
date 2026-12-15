"""CPU-only exploratory development100 metrics after full independent audit."""
import argparse
import csv
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from capstone.phase4b import adapter as a,workflow as w,statistics as stats
from capstone.extension_g import checkpoints as cp
from capstone.phase32.verify_analysis import pair_auc,pair_bootstrap


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    if args.out.resolve().is_relative_to(args.capture.resolve()):raise ValueError('Analysis outside immutable raw capture')
    torch.set_num_threads(1);w.audit(args.capture,args.data,'development');cfg,lock,rows=w.rows_for(args.data,'development')
    records=[];tensors=[]
    for row in rows:
        r,t=cp.load_record(args.capture,row['question_id']);records.append(r);tensors.append(t)
    report=stats.summary(records,'development');y=np.array([r['correct'] for r in records],bool)
    for v in ['R0','R2']:
        for key in ['ic','naive_average','top_right','intermediate_only']:
            value=pair_auc(y,[r['scientific_scores'][v][key] for r in records]);saved=report['methods'][key][v+'_auroc']
            assert (value is None and saved is None) or abs(value-saved)<1e-12
    ci=pair_bootstrap(y,[r['scientific_scores']['R0']['ic'] for r in records],[r['scientific_scores']['R2']['ic'] for r in records])
    saved=report['primary_R2_minus_R0']['interval95'];assert (ci is None and saved is None) or np.allclose(ci,saved,rtol=0,atol=1e-12)
    cells=[]
    for v in ['R0','R2']:
        probs=np.stack([t[v+'_p_yes'].numpy() for t in tensors]);margins=np.stack([t[v+'_margins'].numpy() for t in tensors])
        for l in range(37):
            for j in range(6):
                cells.append(dict(variant=v,returned_entry=l,relative_token=j-6,probability_auroc=stats.auc(y,probs[:,l,j]),margin_auroc=stats.auc(y,margins[:,l,j]),
                    probability_unique=len(np.unique(probs[:,l,j])),margin_unique=len(np.unique(margins[:,l,j])),saturated_zero=int((probs[:,l,j]==0).sum()),saturated_one=int((probs[:,l,j]==1).sum()),mean_probability=float(probs[:,l,j].mean(dtype=float))))
    report['independent_pairwise_and_bootstrap_replay']=True
    report['runtime']=dict(generation_seconds=sum(r['generation_seconds'] for r in records),assessment_seconds=sum(r['assessment_seconds'] for r in records),scientific_CPU_seconds=sum(r['scientific_CPU_seconds'] for r in records),max_allocated_gib=max(r['peak_cuda_allocated_bytes'] for r in records)/2**30,max_reserved_gib=max(r['peak_cuda_reserved_bytes'] for r in records)/2**30)
    args.out.mkdir(parents=True,exist_ok=True);a.write_json(args.out/'summary.json',report)
    with (args.out/'cell_diagnostics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(cells[0]),lineterminator='\n');writer.writeheader();writer.writerows(cells)
    print('Development100 exploratory statistics and independent replay complete; no test access.')


if __name__=='__main__':main()
