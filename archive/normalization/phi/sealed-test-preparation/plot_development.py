"""Plot independently validated development artifacts; no model or test input."""
import argparse,csv,json,os
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,required=True);args=p.parse_args();base=args.analysis
    summary=json.loads((base/'summary.json').read_text());assert summary['status']=='DEVELOPMENT500_INDEPENDENT_AUDIT_AND_EXPLORATORY_ANALYSIS_PASS'
    os.environ['MPLCONFIGDIR']=str(base/'.matplotlib')
    os.environ.setdefault('XDG_CACHE_HOME',str(base/'.cache'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'pdf.fonttype':42,'svg.fonttype':'none'})
    names=['R0','R1','R2','R3'];data=np.load(base/'plot_arrays.npz');cells=list(csv.DictReader((base/'cell_diagnostics.csv').open()));figures=base/'figures';figures.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ['png','pdf','svg']:fig.savefig(figures/(name+'.'+ext),bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(11,7),layout='constrained')
    for k,name in enumerate(names):
        prob=data[name+'_p_yes'];image=axes[0,k].imshow(prob.mean(0),origin='lower',aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[0,k].set_title(name+' mean P(YES)')
        values=np.array([float(c['probability_auroc']) if c['probability_auroc'] not in ['','None'] else np.nan for c in cells if c['variant']==name]).reshape(33,3)
        axes[1,k].imshow(values,origin='lower',aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[1,k].set_title(name+' cell AUROC')
        for ax in axes[:,k]:ax.set_xticks([0,1,2],['−3','−2','−1']);ax.set_xlabel('Relative token');ax.set_yticks([0,8,16,24,32])
    axes[0,0].set_ylabel('Returned entry');axes[1,0].set_ylabel('Returned entry');fig.colorbar(image,ax=axes.ravel().tolist(),shrink=.7,label='Probability / AUROC');fig.suptitle('Development500 · descriptive only · shared states and lexical labels');save(fig,'readout_heatmaps')
    grids={name:np.array([float(c['probability_auroc']) if c['probability_auroc'] not in ['','None'] else np.nan for c in cells if c['variant']==name]).reshape(33,3) for name in names}
    fig,axes=plt.subplots(2,3,figsize=(9,7),layout='constrained')
    for k,name in enumerate(names[1:]):
        difference=axes[0,k].imshow(grids[name]-grids['R0'],origin='lower',aspect='auto',vmin=-.25,vmax=.25,cmap='RdBu_r');axes[0,k].set_title(name+' − R0 cell AUROC')
        correlations=np.array([float(c['margin_spearman']) if c['margin_spearman'] not in ['','None'] else np.nan for c in cells if c['variant']==name]).reshape(33,3)
        rankimage=axes[1,k].imshow(correlations,origin='lower',aspect='auto',vmin=-1,vmax=1,cmap='viridis');axes[1,k].set_title(name+' vs R0 margin ranks')
        for ax in axes[:,k]:ax.set_xticks([0,1,2],['−3','−2','−1']);ax.set_xlabel('Relative token');ax.set_yticks([0,8,16,24,32]);ax.axhline(31.5,color='white',lw=.6)
    axes[0,0].set_ylabel('Returned entry');axes[1,0].set_ylabel('Returned entry');fig.colorbar(difference,ax=axes[0,:].tolist(),label='AUROC difference',extend='both');fig.colorbar(rankimage,ax=axes[1,:].tolist(),label='Spearman correlation');fig.suptitle('Descriptive cell changes · final returned row unchanged');save(fig,'cell_discrimination_and_ranking_changes')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),layout='constrained');y=data['labels'];colors=np.where(y,'#0072B2','#D55E00')
    for ax,name in zip(axes,['R1','R2','R3']):
        ax.scatter(data['R0_ic'],data[name+'_ic'],s=11,c=colors,alpha=.55,linewidths=0);ax.plot([0,1],[0,1],color='black',lw=.7,ls='--');ax.set(xlim=(0,1),ylim=(0,1),xlabel='R0 IC',ylabel=name+' IC',title=name+' vs R0')
    fig.suptitle('Shared-query IC changes · blue=lexically correct, orange=incorrect');save(fig,'aggregate_score_pairs')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),layout='constrained')
    layers=list(csv.DictReader((base/'layer_summary.csv').open()));colors=['#0072B2','#009E73','#D55E00','#CC79A7']
    for name,color in zip(names,colors):
        selected=[x for x in layers if x['variant']==name];axes[0].plot(range(33),[float(x['margin_rms_over_queries_tokens']) for x in selected],label=name,color=color)
        axes[1].hist(data[name+'_ic'],bins=np.linspace(0,1,21),histtype='step',label=name,color=color)
    axes[0].set(xlabel='Returned entry',ylabel='RMS Yes−No margin',yscale='log');axes[0].legend(frameon=False);axes[1].set(xlabel='IC',ylabel='Queries')
    rows=summary['methods'];axes[2].plot(range(4),[r['ic_auroc'] for r in rows],'o-',label='IC');axes[2].plot(range(4),[r['naive_average_auroc'] for r in rows],'s--',label='Naive mean');axes[2].axhline(rows[0]['top_right_auroc'],color='grey',ls=':',label='Shared top-right');axes[2].set_xticks(range(4),names);axes[2].set(ylabel='AUROC',ylim=(0,1));axes[2].legend(frameon=False)
    fig.suptitle('Development diagnostics · no method selection or tuning');save(fig,'scale_score_auc_diagnostics')
    print('Four figure families saved as PNG/PDF/SVG; no new inference or fitting.')
if __name__=='__main__':main()
