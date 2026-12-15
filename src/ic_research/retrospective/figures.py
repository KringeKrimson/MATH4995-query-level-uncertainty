"""Render aggregate CSVs as publication-ready PDFs and screen-readable PNGs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .inputs import CAPTURE_TIER, read_csv

INK = '#122733'
SLATE = '#415662'
TEAL = '#08766e'
RUST = '#ad5035'
GRAY = '#708089'
GRID = '#dce4e7'
PALE = '#edf4f4'


def clean(ax, grid_axis='x'):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(axis='both', length=0, pad=6, labelsize=9, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, lw=.7)


def heading(fig, title, caption):
    fig.suptitle(title, x=.06, ha='left', y=.985, color=INK, fontsize=18, fontweight='bold')
    fig.text(.06, .985 - 24 / (72 * fig.get_figheight()), caption, ha='left', va='top', color=SLATE, fontsize=9.5)


def save(fig, directory, name):
    for suffix in ('png', 'pdf'):
        metadata = {'CreationDate': None, 'ModDate': None} if suffix == 'pdf' else None
        fig.savefig(directory / f'{name}.{suffix}', dpi=220, facecolor='white', metadata=metadata)
    plt.close(fig)


def forest(out, folder, requested, filename):
    rows = read_csv(out / 'factorial_contrasts.csv')
    rows = [r for r in rows if r['readout'] != 'R2-R0']
    cohort_order = []
    for group in ('regular', 'anomaly', 'capture'):
        for r in rows:
            if r['contrast'] != 'I-F':
                continue
            code = 'capture' if r['tier'] == CAPTURE_TIER else 'anomaly' if r['anomalous'] == 'True' else 'regular'
            if code == group:
                cohort_order.append((group, r['cohort'], r['readout'], r['label']))
    y_positions, header_positions, cursor = [], [], 0
    for i, (group, _, _, _) in enumerate(cohort_order):
        if i == 0 or group != cohort_order[i-1][0]:
            if i:
                cursor += .65
            header_positions.append((group, cursor))
            cursor += 1
        y_positions.append(cursor)
        cursor += 1
    headers = {'regular': 'Released-artifact retrospective', 'anomaly': 'Released artifact · anomalous cohort',
               'capture': 'Capstone-capture retrospective'}
    fig, axes = plt.subplots(1, len(requested), figsize=(11.8 if len(requested) == 2 else 13.8, 8.3), sharey=True)
    fig.subplots_adjust(left=.245 if len(requested) == 2 else .214, bottom=.11, right=.97, top=.86, wspace=.2)
    heading(fig, 'Incremental AUROC from the two aggregation axes',
            'Paired question-level 95% intervals · shading marks the exploratory ±0.01 AUROC yardstick')
    for j, (code, title) in enumerate(requested):
        ax = axes[j]
        clean(ax)
        ax.axvspan(-.01, .01, color=PALE, zorder=-1)
        ax.axvline(0, color=GRAY, lw=1.0, ls='--')
        for y, (group, cohort, readout, label) in zip(y_positions, cohort_order):
            r, = [r for r in rows if (r['cohort'], r['readout'], r['contrast']) == (cohort, readout, code)]
            value = float(r['point'])
            color = RUST if group == 'anomaly' else TEAL if group == 'capture' else INK
            if r['ci_low']:
                lower, upper = float(r['ci_low']), float(r['ci_high'])
                ax.plot([lower, upper], [y, y], color=color, lw=1.55)
                ax.vlines([lower, upper], y-.12, y+.12, color=color, lw=.85)
            ax.scatter(value, y, color=color, marker='s' if readout == 'R2' else 'o', s=23, zorder=3)
            if j == 0:
                label = f'{label} · {readout}' if group == 'capture' else f'{label} (n=250)' if group == 'anomaly' else label
                ax.text(-.045, y, label, transform=ax.get_yaxis_transform(), ha='right', va='center', color=INK, fontsize=9)
        if j == 0:
            for group, y in header_positions:
                ax.text(-.045, y, headers[group], transform=ax.get_yaxis_transform(), ha='right', va='center',
                        color=SLATE, fontsize=8.5, fontweight='bold')
        ax.set_yticks([])
        ax.set_ylim(cursor-.4, -.6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_title(title, fontsize=11, loc='left', color=INK, pad=9, fontweight='bold')
        ax.set_xlabel('AUROC difference', fontsize=9, color=SLATE, labelpad=8)
    fig.text(.06, .033, 'Exact ties receive half credit. Released SciQ cohorts with repeats resample whole question clusters.',
             fontsize=9, color=SLATE)
    save(fig, folder, filename)


def movement(out, folder):
    data = read_csv(out / 'pair_movement.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), sharex=True)
    fig.subplots_adjust(top=.72, bottom=.22, left=.13, right=.975, wspace=.18)
    heading(fig, 'A small AUROC change can hide offsetting pair changes',
            'Capstone-capture retrospective · fixed correctness labels · 95% question-bootstrap intervals')
    for idx, (ax, cohort) in enumerate(zip(axes, ('capture_phi', 'capture_qwen3'))):
        rows = [r for r in data if r['cohort'] == cohort]
        clean(ax)
        ax.axvline(0, color=GRAY, lw=1)
        for i, r in enumerate(rows):
            value, lo, hi = (100 * float(r[k]) for k in ('gain', 'gain_ci_low', 'gain_ci_high'))
            loss, loss_lo, loss_hi = (100 * float(r[k]) for k in ('loss', 'loss_ci_low', 'loss_ci_high'))
            net = 100 * float(r['net'])
            ax.barh(i, value, height=.42, color=TEAL)
            ax.barh(i, -loss, height=.42, color=RUST)
            ax.plot([lo, hi], [i, i], color=INK, lw=1.25, zorder=3)
            ax.plot([-loss_hi, -loss_lo], [i, i], color=INK, lw=1.25, zorder=3)
            ax.scatter(net, i, marker='D', s=29, c='white', edgecolors=INK, lw=1, zorder=4)
        ax.set_yticks(range(3), ['Full IC', 'Intermediate only', 'Final row'] if idx == 0 else ['','',''])
        ax.set_ylim(2.6, -.65)
        ax.set_title(rows[0]['label'], loc='left', color=INK, fontweight='bold', fontsize=11, pad=20)
        ax.text(0, 1.035, f"Full IC gross {100*float(rows[0]['gross']):.2f} pp · net {100*float(rows[0]['net']):+.2f} pp",
                transform=ax.transAxes, ha='left', va='bottom', color=SLATE, fontsize=9)
        ax.set_xlabel('Change in pair credit (percentage points)', fontsize=9, color=SLATE, labelpad=7)
    fig.text(.115, .052, 'Spoiled credit (left)', color=RUST, fontsize=9, fontweight='bold')
    fig.text(.27, .052, 'Corrected credit (right)', color=TEAL, fontsize=9, fontweight='bold')
    fig.text(.45, .052, '◇  Net change', color=INK, fontsize=9, fontweight='bold')
    save(fig, folder, 'pair_movement')


def cells(out, folder):
    data = read_csv(out / 'cell_contributions.csv')
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), sharex='col')
    fig.subplots_adjust(top=.83, bottom=.12, left=.20, right=.975, wspace=.23, hspace=.45)
    heading(fig, 'Weighted contributions of the six retained cells',
            'Capstone-capture retrospective · R2 minus R0 · offsets measured from the final entry and token')
    for i, cohort in enumerate(('capture_phi', 'capture_qwen3')):
        rows = [r for r in data if r['cohort'] == cohort]
        for j, (ax, estimand, title) in enumerate(zip(axes[i], ('mean_signed', 'mean_absolute'),
                                                     ('Mean signed contribution', 'Mean absolute contribution'))):
            clean(ax)
            vals = [float(r[estimand]) for r in rows]
            colors = [GRAY if not r['entry_offset'] else TEAL if val >= 0 else RUST for r, val in zip(rows, vals)]
            ax.axvline(0, color=GRAY, lw=.85)
            ax.barh(range(len(vals)), vals, color=colors, height=.65)
            if j == 0:
                labels = [r['cell'] if not r['entry_offset'] else f"Entry {r['entry_offset']} · token {r['token_offset']}" for r in rows]
                ax.set_yticks(range(len(vals)), labels)
            else:
                ax.set_yticks([])
            ax.set_ylim(len(vals)-.4, -.6)
            ax.set_title(f"{rows[0]['model']} · {title}", loc='left', fontsize=10.5, color=INK, fontweight='bold')
            if i == 1:
                ax.set_xlabel('Weighted YES probability difference', fontsize=9, color=SLATE)
    fig.text(.06, .033, 'Rows share the original weights. Gray represents the net omitted-cell contribution.',
             color=SLATE, fontsize=9)
    save(fig, folder, 'cell_contributions')


def label_envelopes(out, folder):
    data = [r for r in read_csv(out / 'label_sensitivity.csv') if r['comparison'] == 'I2-I0' and int(r['budget']) <= 100]
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(top=.79, bottom=.23, left=.105, right=.97, wspace=.15)
    heading(fig, 'How adversarial label flips can move the IC contrast',
            'Capstone-capture retrospective · exact attainable extrema · R2 minus R0 AUROC')
    for ax, cohort in zip(axes, ('capture_phi', 'capture_qwen3')):
        data_model = [r for r in data if r['cohort'] == cohort]
        clean(ax, 'y')
        ax.axhline(0, color=GRAY, lw=1, ls='--')
        ax.axhspan(-.01, .01, color=PALE, zorder=-2)
        for regime, color in [('unrestricted', RUST), ('evaluator_disagreement', TEAL)]:
            rows = [r for r in data_model if r['eligibility'] == regime and r['prevalence_mode'] == 'variable']
            b = [int(r['budget']) for r in rows]
            lows, highs = ([float(r[k]) for r in rows] for k in ('min', 'max'))
            ax.fill_between(b, lows, highs, color=color, alpha=.12, step='post')
            ax.step(b, lows, color=color, lw=1.35, where='post')
            ax.step(b, highs, color=color, lw=1.35, where='post')
        ax.set_title(data_model[0]['label'], loc='left', fontweight='bold', fontsize=11, color=INK)
        ax.set_xlabel('Maximum number of label flips', fontsize=9, color=SLATE)
    axes[0].set_ylabel('R2 − R0 AUROC', fontsize=9, color=SLATE)
    fig.text(.105, .093, 'Any query eligible', color=RUST, fontsize=9, fontweight='bold')
    fig.text(.29, .093, 'Evaluator disagreement only', color=TEAL, fontsize=9, fontweight='bold')
    fig.text(.105, .048, 'Variable prevalence shown through 100 flips. Full tested ranges and fixed-prevalence controls are in the table.',
             color=SLATE, fontsize=8.5)
    save(fig, folder, 'label_sensitivity')


def thresholds(out, folder):
    data = [r for r in read_csv(out / 'threshold_uncertainty.csv') if float(r['target']) == .25 and
            r['policy_or_contrast'] == 'transfer_minus_baseline' and r['estimand'] == 'coverage_change']
    fig, ax = plt.subplots(figsize=(8.8, 3.65))
    fig.subplots_adjust(top=.75, bottom=.23, left=.23, right=.96)
    heading(fig, 'Coverage increase after transferring the R0 cutoff',
            'Capstone-capture retrospective · target 25% development coverage · paired 95% intervals')
    clean(ax)
    ax.axvline(0, color=GRAY, lw=.85, ls='--')
    names = ['Phi · TriviaQA', 'Qwen-3B · TriviaQA']
    for i, name in enumerate(names):
        for mode, color, y, marker in [('fixed_cutoffs', GRAY, i-.125, 's'), ('estimated_cutoffs', TEAL, i+.125, 'o')]:
            r, = [r for r in data if r['label'] == name and r['uncertainty_regime'] == mode]
            point, lo, hi = [100 * float(r[key]) for key in ('observed', 'ci_low', 'ci_high')]
            ax.plot([lo, hi], [y, y], lw=2, color=color)
            ax.scatter(point, y, marker=marker, color=color, s=35, zorder=3)
    ax.set_yticks(range(2), names)
    ax.set_xlim(left=0)
    ax.set_ylim(1.59, -.62)
    ax.set_xlabel('Evaluation coverage increase (percentage points)', color=SLATE, fontsize=9, labelpad=8)
    fig.text(.23, .052, '■  Fixed cutoffs', color=GRAY, fontsize=9, fontweight='bold')
    fig.text(.42, .052, '●  Development cutoffs re-estimated on each draw', color=TEAL, fontsize=9, fontweight='bold')
    save(fig, folder, 'threshold_uncertainty')


def render(out):
    folder = out / 'figures'
    folder.mkdir(exist_ok=True)
    matplotlib.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.unicode_minus': True})
    forest(out, folder, [('I-F', 'Layer effect with weighted tokens'), ('F-P', 'Token effect in the final row')], 'factorial_primary')
    forest(out, folder, [('L-P', 'Layer effect at the final token'), ('I-L', 'Token effect across layers'),
                         ('Interaction', 'Layer × token interaction')], 'factorial_additional')
    movement(out, folder)
    cells(out, folder)
    if (out / 'label_sensitivity.csv').exists():
        label_envelopes(out, folder)
    if (out / 'threshold_uncertainty.csv').exists():
        thresholds(out, folder)
    return sorted(str(p.relative_to(out)) for p in Path(folder).glob('*') if p.suffix in ('.pdf', '.png'))
