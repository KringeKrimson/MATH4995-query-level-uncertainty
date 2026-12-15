"""Figures from validated exploratory aggregate tables and private cached curve arrays."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(base, out):
    audit = json.loads((base/'independent_validation.json').read_text())
    assert audit['status']=='INDEPENDENT_CPU_VALIDATION_PASS'
    summary = json.loads((base/'summary.json').read_text())
    arrays = np.load(base/'private_plot_arrays.npz',allow_pickle=False)
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    colors={'R0':'#28649a','R2':'#c46824'}
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    for ax,model in zip(axes,['Phi','Qwen']):
        for variant in ['R0','R2']:
            risk=arrays[model+'_'+variant+'_risk'];row=next(r for r in summary['ranking'] if r['model']==model and r['variant']==variant)
            ax.plot(np.arange(1,2001)/2000,risk,color=colors[variant],label=f"{variant}: AURC {row['AURC_right_step']:.4f}",lw=1.6)
        ax.axhline(1-row['accuracy'],c='#777777',ls=':',lw=1,label='All-query lexical error')
        ax.axvspan(0,.1,color='#eeeeee',zorder=-1)
        ax.set(xlabel='Accepted fraction (coverage)',ylabel='Lexical error among accepted',title=model+' / 2,000 evaluation queries',xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=8,loc='lower right');ax.spines[['right','top']].set_visible(False)
    fig.suptitle('Post-hoc exploratory: rank-based selective risk\nFixed answers and labels; low-coverage region is especially unstable',fontsize=12)
    for ext in ['png','svg']:fig.savefig(out/('risk_coverage.'+ext),dpi=240)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8),layout='constrained')
    styles=[('R0','R0','#28649a','o'),('R0','R2','#c46824','s'),('R2','R2','#307858','^'),('R2','R0','#8754a0','D')]
    for ax,model in zip(axes,['Phi','Qwen']):
        ax.plot([0,1],[0,1],ls=':',c='#888888',lw=1)
        for source,evaluated,color,marker in styles:
            rows=sorted([r for r in summary['threshold_transfer'] if r['model']==model and r['threshold_source']==source and r['evaluated_score']==evaluated],key=lambda r:r['target_coverage'])
            ax.plot([r['target_coverage'] for r in rows],[r['coverage'] for r in rows],marker=marker,color=color,label=source+' threshold → '+evaluated,lw=1.5)
        n=500 if model=='Phi' else 100
        ax.set(title=f'{model}: development n={n}',xlabel='Development coverage target',ylabel='Actual evaluation coverage',xlim=(.2,.8),ylim=(0,1))
        ax.set_xticks([.25,.5,.75]);ax.spines[['right','top']].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=9)
    fig.suptitle('Post-hoc exploratory: numerical thresholds do not transfer unchanged\nThresholds use development scores only; no risk guarantee',fontsize=12)
    for ext in ['png','svg']:fig.savefig(out/('threshold_transfer.'+ext),dpi=240)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.5),layout='constrained')
    for col,model in enumerate(['Phi','Qwen']):
        rows=sorted([r for r in summary['lambda_grid'] if r['model']==model],key=lambda r:r['final_mass'])
        x=[r['final_mass'] for r in rows]
        axes[0,col].plot(x,[r['AUROC_R2_minus_R0'] for r in rows],'-o',color=colors['R0'],ms=3)
        axes[1,col].plot(x,[100*r['churn25'] for r in rows],'-o',color=colors['R2'],ms=3)
        axes[0,col].axhline(0,c='#888888',ls=':',lw=1)
        axes[0,col].set(title=model,ylabel='R2 − R0 AUROC',ylim=(-.03,.006))
        axes[1,col].set(ylabel='Top-quarter churn (%)',xlabel='Final-row weight λ',ylim=(0,35))
        for ax in axes[:,col]:
            ax.axvline(summary['final_mass_original'],c='#666666',ls='--',lw=1)
            ax.set_xlim(0,1);ax.spines[['right','top']].set_visible(False)
    fig.suptitle('Post-hoc exploratory: vary final-row mass alone\nConditional intermediate/token weights fixed; dashed line = original IC',fontsize=12)
    for ext in ['png','svg']:fig.savefig(out/('final_mass.'+ext),dpi=240)
    plt.close(fig)
    for name in ['risk_coverage','threshold_transfer','final_mass']:
        path=out/(name+'.svg')
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();main(args.analysis,args.out)
