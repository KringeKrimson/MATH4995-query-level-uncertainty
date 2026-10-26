"""Descriptive comparison of independently completed frozen studies; no refitting."""
import argparse
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]


def compare(qwen_path,out):
    q=json.loads(qwen_path.read_text());assert q['status']=='PROSPECTIVE_QWEN_TEST_PRIMARY' and q['n']==2000
    assert q['independent_pairwise_AUROC_and_bootstrap_replay']
    phi=json.loads((ROOT/'capstone/phase33/evidence/test_summary.json').read_text())
    dev=json.loads((ROOT/'capstone/phase4c/evidence/development_summary.json').read_text())
    mechanisms=list(csv.DictReader((ROOT/'capstone/phase4a/evidence/comparison.csv').open()))
    phiw=next(r for r in mechanisms if r['aggregation']=='alpha1' and r['score']=='aggregate')
    phii=next(r for r in mechanisms if r['aggregation']=='alpha1' and r['score']=='intermediate_only')
    phi0=next(r for r in phi['methods'] if r['variant']=='R0');phi2=next(r for r in phi['methods'] if r['variant']=='R2')
    records=[dict(study='Phi held-out',primary_status='FROZEN_CONFIRMATORY_PRIMARY',intermediate_status='POST_HOC_EXPLORATORY',n=2000,positive=phi['positive'],accuracy=phi['positive']/2000,
        R0_weighted_AUROC=phi0['ic_auroc'],R2_weighted_AUROC=phi2['ic_auroc'],weighted_delta=phi['primary_R2_minus_R0']['estimate'],CI_low=phi['primary_R2_minus_R0']['interval95'][0],CI_high=phi['primary_R2_minus_R0']['interval95'][1],
        R0_naive_AUROC=phi0['naive_average_auroc'],R2_naive_AUROC=phi2['naive_average_auroc'],R0_intermediate_AUROC=float(phii['R0_auroc']),R2_intermediate_AUROC=float(phii['R2_auroc']),
        weighted_churn=float(phiw['accepted_churn']),intermediate_churn=float(phii['accepted_churn']),weighted_R0_errors=int(phiw['R0_accepted_errors']),weighted_R2_errors=int(phiw['R2_accepted_errors']),
        contraction=float(phiw['intermediate_mass']),mean_abs_delta_IC=float(phiw['delta_mean_abs']),mean_abs_delta_intermediate=float(phii['delta_mean_abs']))]
    for name,s,status in [('Qwen development',dev,'EXPLORATORY_DEVELOPMENT_ONLY'),('Qwen held-out',q,'PROSPECTIVE_HELD_OUT_PRIMARY')]:
        records.append(dict(study=name,primary_status=status,intermediate_status='PREDECLARED_DESCRIPTIVE' if s['n']==2000 else 'EXPLORATORY_DEVELOPMENT_ONLY',n=s['n'],positive=s['positive'],accuracy=s['accuracy'],
            R0_weighted_AUROC=s['methods']['ic']['R0_auroc'],R2_weighted_AUROC=s['methods']['ic']['R2_auroc'],weighted_delta=s['primary_R2_minus_R0']['estimate'],CI_low=s['primary_R2_minus_R0']['interval95'][0],CI_high=s['primary_R2_minus_R0']['interval95'][1],
            R0_naive_AUROC=s['methods']['naive_average']['R0_auroc'],R2_naive_AUROC=s['methods']['naive_average']['R2_auroc'],R0_intermediate_AUROC=s['methods']['intermediate_only']['R0_auroc'],R2_intermediate_AUROC=s['methods']['intermediate_only']['R2_auroc'],
            weighted_churn=s['methods']['ic']['churn'],intermediate_churn=s['methods']['intermediate_only']['churn'],weighted_R0_errors=s['methods']['ic']['accepted_errors']['R0'],weighted_R2_errors=s['methods']['ic']['accepted_errors']['R2'],
            contraction=s['decomposition']['intermediate_mass'],mean_abs_delta_IC=s['decomposition']['mean_abs_delta_IC'],mean_abs_delta_intermediate=s['decomposition']['mean_abs_delta_intermediate']))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'study_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.5,3.5),layout='constrained');ax.axvspan(-.01,.01,color='#d5ead8',alpha=.6,label='Frozen practical margin ±0.01');ax.axvline(0,color='black',lw=.8)
    for i,r in enumerate(records):
        ax.errorbar(r['weighted_delta'],i,xerr=[[r['weighted_delta']-r['CI_low']],[r['CI_high']-r['weighted_delta']]],fmt='o',capsize=4,color='#737373' if i==1 else '#24588d')
    ax.set_yticks(range(3),['Phi held-out: frozen primary','Qwen development: exploratory','Qwen held-out: prospective primary']);ax.invert_yaxis();ax.set(xlabel='AUROC(R2 weighted IC) − AUROC(R0 weighted IC)',title='Within-model paired contrasts; independent cohorts and label distributions');ax.legend(loc='best',fontsize=8)
    fig.savefig(out/'primary_contrasts.png',dpi=220);fig.savefig(out/'primary_contrasts.pdf');plt.close(fig)
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--qwen-summary',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();compare(args.qwen_summary,args.out)
