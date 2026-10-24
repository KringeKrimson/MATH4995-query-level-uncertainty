"""Publication figures from validated held-out analysis; no inference or fitting."""
import argparse,csv,json,os
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True);a=p.parse_args();base=a.analysis
    s=json.loads((base/'test_summary.json').read_text());extra=json.loads((base/'independent_supplement.json').read_text())
    assert s['status']=='AUTHORIZED_TEST2000_FROZEN_ANALYSIS_COMPLETE' and extra['status']=='TEST2000_INDEPENDENT_AUDIT_AND_FROZEN_ANALYSIS_REPLAY_PASS'
    os.environ['MPLCONFIGDIR']=str(base/'.matplotlib');os.environ['XDG_CACHE_HOME']=str(base/'.cache')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'pdf.fonttype':42,'svg.fonttype':'none'})
    names=['R0','R1','R2','R3'];colors=['#0072B2','#009E73','#D55E00','#CC79A7']
    data=np.load(base/'plot_arrays.npz');cells=list(csv.DictReader((base/'independent_cell_diagnostics.csv').open()));layers=list(csv.DictReader((base/'layer_summary.csv').open()));figures=base/'figures';figures.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ['png','pdf','svg']:
            target=figures/(name+'.'+ext);fig.savefig(target,bbox_inches='tight')
            if ext=='svg':target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
        plt.close(fig)
    def grid(name,key):return np.array([float(c[key]) if c[key] not in ['','None'] else np.nan for c in cells if c['variant']==name]).reshape(33,3)
    effect=s['primary_R2_minus_R0'];fig,ax=plt.subplots(figsize=(8,2.9),layout='constrained');ax.axvspan(-.01,.01,color='#e6e6e6',label='Predefined practical margin ±0.01');ax.axvline(0,color='black',lw=.8,ls=':')
    if effect['interval95'] is not None:
        lo,hi=effect['interval95'];v=effect['estimate'];ax.errorbar(v,0,xerr=np.array([[v-lo],[hi-v]]),fmt='o',color=colors[2],capsize=5,lw=2);ax.text(v,.28,f'{v:+.5f} [{lo:+.5f}, {hi:+.5f}]',ha='center');ax.set_xlim(min(-.015,lo-.005),max(.015,hi+.005))
    ax.set(yticks=[0],yticklabels=['Held-out 2,000'],ylim=(-.45,.65),xlabel='AUROC(R2 IC) − AUROC(R0 IC)',title='Primary held-out contrast · 95% paired stratified bootstrap interval');ax.legend(loc='lower center',frameon=False);save(fig,'primary_paired_effect')
    fig,axes=plt.subplots(2,4,figsize=(11,7),layout='constrained')
    for k,n in enumerate(names):
        image=axes[0,k].imshow(data[n+'_p_yes'].mean(0),origin='lower',aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[0,k].set_title(n+' mean P(YES)');axes[1,k].imshow(grid(n,'probability_auroc'),origin='lower',aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[1,k].set_title(n+' cell AUROC')
        for ax in axes[:,k]:ax.set_xticks([0,1,2],['−3','−2','−1']);ax.set_xlabel('Relative token');ax.set_yticks([0,8,16,24,32]);ax.axhline(31.5,color='white',lw=.6)
    axes[0,0].set_ylabel('Returned entry');axes[1,0].set_ylabel('Returned entry');fig.colorbar(image,ax=axes.ravel().tolist(),shrink=.7,label='Probability / AUROC');fig.suptitle('Held-out cell diagnostics · lexical target · descriptive');save(fig,'readout_heatmaps')
    fig,axes=plt.subplots(2,3,figsize=(9,7),layout='constrained')
    for k,n in enumerate(names[1:]):
        image=axes[0,k].imshow(grid(n,'probability_auroc')-grid('R0','probability_auroc'),origin='lower',aspect='auto',vmin=-.05,vmax=.05,cmap='RdBu_r');axes[0,k].set_title(n+' − R0 cell AUROC');rankimage=axes[1,k].imshow(grid(n,'margin_spearman'),origin='lower',aspect='auto',vmin=.75,vmax=1,cmap='viridis');axes[1,k].set_title(n+' vs R0 margin ranks')
        for ax in axes[:,k]:ax.set_xticks([0,1,2],['−3','−2','−1']);ax.set_xlabel('Relative token');ax.set_yticks([0,8,16,24,32])
    axes[0,0].set_ylabel('Returned entry');axes[1,0].set_ylabel('Returned entry');fig.colorbar(image,ax=axes[0,:].tolist(),label='Cell AUROC change',extend='both');fig.colorbar(rankimage,ax=axes[1,:].tolist(),label='Spearman correlation');fig.suptitle('Individual-cell discrimination and ordering · descriptive');save(fig,'cell_changes')
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
    for n,c in zip(names,colors):
        rows=[r for r in layers if r['variant']==n];axes[0].plot(range(33),[float(r['margin_rms']) for r in rows],label=n,color=c);axes[1].hist(data[n+'_ic'],bins=np.linspace(0,1,21),histtype='step',color=c,label=n)
    axes[0].set(xlabel='Returned entry',ylabel='RMS Yes−No margin',yscale='log');axes[0].legend(frameon=False);axes[1].set(xlabel='IC',ylabel='Queries')
    rows=s['methods'];axes[2].plot(range(4),[r['ic_auroc'] for r in rows],'o-',label='Weighted IC');axes[2].plot(range(4),[r['naive_average_auroc'] for r in rows],'s--',label='Naive average');axes[2].axhline(rows[0]['top_right_auroc'],color='grey',ls=':',label='Shared top-right');axes[2].set_xticks(range(4),names);axes[2].set(ylabel='AUROC',ylim=(0,1));axes[2].legend(frameon=False);fig.suptitle('Layer scale, aggregate scores and discrimination · descriptive');save(fig,'scale_score_auc')
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained');label=data['labels'];col=np.where(label,colors[0],colors[2])
    for ax,n in zip(axes,names[1:]):
        ax.scatter(data['R0_ic'],data[n+'_ic'],s=6,c=col,alpha=.35,linewidths=0,rasterized=True);ax.plot([0,1],[0,1],color='black',lw=.7,ls='--');ax.set(xlim=(0,1),ylim=(0,1),xlabel='R0 IC',ylabel=n+' IC',title=n+' vs R0')
    fig.suptitle('Shared-query score changes · blue: lexical positive; orange: lexical negative');save(fig,'aggregate_score_pairs')
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained');coverage=s['coverage25_percent'];x=np.arange(4)
    errors=np.array([coverage[n]['accepted_errors'] for n in names]);axes[0].bar(x,500-errors,color=colors[0],label='Lexical positives');axes[0].bar(x,errors,bottom=500-errors,color=colors[2],label='Lexical negatives');axes[0].set_xticks(x,names);axes[0].set(ylabel='Accepted queries (fixed k=500)',ylim=(0,550));fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False,fontsize=8)
    axes[1].bar(x,[100*coverage[n]['churn'] for n in names],color=colors);axes[1].set_xticks(x,names);axes[1].set(ylabel='Accepted-set churn from R0 (%)')
    for n,c in zip(names,colors):
        pr=data[n+'_p_yes'];axes[2].plot(range(33),100*(pr==1).mean((0,2)),color=c,label=n)
    axes[2].set(xlabel='Returned entry',ylabel='Exactly-one P(YES) cells (%)');axes[2].legend(frameon=False);fig.suptitle('Fixed-coverage selection and float32 saturation · descriptive');save(fig,'coverage_and_saturation')
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
    for n,c in zip(names,colors):
        rows=[r for r in layers if r['variant']==n];axes[0].plot(range(29,33),[float(r['mean_IC_contribution']) for r in rows[29:]],'o-',label=n,color=c)
        if n!='R0':axes[1].plot(range(29,33),[float(r['mean_abs_IC_contribution_change_vs_R0']) for r in rows[29:]],'o-',label=n,color=c)
    axes[0].set(xlabel='Returned entry',ylabel='Mean contribution to weighted IC');axes[1].set(xlabel='Returned entry',ylabel='Mean absolute contribution change vs R0');axes[0].set_xticks([29,30,31,32]);axes[1].set_xticks([29,30,31,32]);axes[0].legend(frameon=False);axes[1].legend(frameon=False);fig.suptitle('Fixed attenuation concentrates weight near the unchanged final row');save(fig,'attenuation_contributions')
    print('Seven figure families saved as PNG, PDF and SVG; no fitting or inference.')

if __name__=='__main__':main()
