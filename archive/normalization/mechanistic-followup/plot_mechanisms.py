"""Publication figures of the fixed post-hoc CPU diagnostics; no inference."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analysis', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(a.analysis/'.matplotlib')
    os.environ['XDG_CACHE_HOME'] = str(a.analysis/'.cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 240, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    s = json.loads((a.analysis/'summary.json').read_text())
    assert s['status'] == 'POST_HOC_EXPLORATORY_ON_UNSEALED_PHI_TEST2000'
    rows = s['metrics']; names = ['alpha0.5', 'alpha1', 'alpha2', 'naive']
    agg = [next(r for r in rows if r['aggregation'] == n and r['score'] == 'aggregate') for n in names]
    inter = [next(r for r in rows if r['aggregation'] == n and r['score'] == 'intermediate_only') for n in names]
    x = np.arange(4); blue, orange = '#0072B2', '#D55E00'

    def save(fig, name):
        for ext in ['png', 'pdf', 'svg']:
            p = a.out/(name+'.'+ext); fig.savefig(p, bbox_inches='tight')
            if ext == 'svg': p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    axes[0, 0].bar(x, [r['final_mass'] for r in agg], color='#bdbdbd', label='Shared final row')
    axes[0, 0].bar(x, [r['intermediate_mass'] for r in agg], bottom=[r['final_mass'] for r in agg], color=blue, label='Altered intermediate rows')
    axes[0, 0].set(ylabel='Layer weight mass', ylim=(0, 1.2)); axes[0, 0].legend(frameon=False, fontsize=8)
    for target, label, color, marker in [(inter, 'Intermediate only', orange, 's'), (agg, 'Full aggregate', blue, 'o')]:
        axes[0, 1].plot(x, [r['delta_mean_abs'] for r in target], marker+'-', color=color, label=label)
        axes[1, 0].plot(x, [r['auroc_difference'] for r in target], marker+'-', color=color, label=label)
        axes[1, 1].plot(x, [100*r['accepted_churn'] for r in target], marker+'-', color=color, label=label)
    axes[0, 1].set(ylabel='Mean |R2 − R0| score difference')
    axes[0, 1].legend(frameon=False)
    axes[1, 0].axhline(0, color='grey', lw=.8); axes[1, 0].set(ylabel='AUROC(R2) − AUROC(R0)')
    axes[1, 1].set(ylabel='R0/R2 accepted-set churn (%)')
    for ax in axes.ravel(): ax.set_xticks(x, ['α=0.5', 'α=1', 'α=2', 'Naive']); ax.set_xlabel('Aggregation (fixed; no selection)')
    fig.suptitle('Phi–TriviaQA · post-hoc exploratory on unsealed test2000\nExact score attenuation does not imply invariant rankings or AUROC')
    save(fig, 'attenuation_and_sensitivity')
    arrays = np.load(a.analysis/'private_plot_arrays.npz', allow_pickle=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    for ax, suffix, label in zip(axes, ['intermediate', 'ic'], ['Intermediate only J', 'Weighted IC']):
        p, q = arrays['alpha1_R0_'+suffix], arrays['alpha1_R2_'+suffix]
        ax.scatter(p, q, s=5, color=blue, alpha=.25, rasterized=True, linewidths=0)
        ax.plot([0, 1], [0, 1], '--', color='black', lw=.7)
        ax.set(xlabel='R0 '+label, ylabel='R2 '+label, xlim=(0, 1), ylim=(0, 1))
    fig.suptitle('Original α=1 · shared final row anchors IC\nPost-hoc exploratory · same 2,000 queries · no semantic relabeling')
    save(fig, 'shared_final_anchor')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    for target, label, style in [(agg, 'Aggregate', 'o-'), (inter, 'Intermediate only', 's--')]:
        for variant, color in [('R0', blue), ('R2', orange)]:
            axes[0].plot(x, [100*r[variant+'_mean_weight_mass_on_endpoints'] for r in target], style, color=color, label=variant+' '+label)
        axes[1].plot(x, [r['spearman_R0_R2'] for r in target], style, label=label)
    axes[0].set(ylabel='Mean weight mass at exact P=0 or 1 (%)'); axes[0].legend(frameon=False, fontsize=7)
    axes[1].set(ylabel='Spearman(R0, R2)', ylim=(.75, 1.01)); axes[1].legend(frameon=False)
    for ax in axes: ax.set_xticks(x, ['α=0.5', 'α=1', 'α=2', 'Naive'])
    fig.suptitle('Post-hoc exploratory · weighting changes endpoint mass, not cached saturation')
    save(fig, 'saturation_and_ranking')
    print('Three exploratory figure families saved as PNG/PDF/SVG.')


if __name__ == '__main__': main()
