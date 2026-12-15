"""Offline, CPU/stdlib-only artifact validation, comparison tables and heatmap tables."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path

from contracts import CURRENT, REFERENCE, compare, require


def mean_matrix(matrices):
    return [[None if matrices[0][l][n] is None else
             sum(m[l][n] for m in matrices)/len(matrices)
             for n in range(3)] for l in range(len(matrices[0]))]


def matrix_csv(path, matrix):
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['hidden_state_index', 'relative_-3', 'relative_-2', 'relative_-1'])
        writer.writerows([[i]+row for i,row in enumerate(matrix)])


def heatmap_table(matrix, title, difference=False):
    # Colored numerical table: no plotting dependency, CDN, or network required.
    magnitude = max([abs(v) for row in matrix for v in row if v is not None] or [1]) or 1
    rows = []
    for l in range(len(matrix)-1, -1, -1):
        row = matrix[l]
        label = f'{l}: '+('embedding' if l == 0 else 'final RMSNorm' if l == len(matrix)-1 else f'after block {l}')
        cells = []
        for n,v in enumerate(row):
            if v is None:
                cells.append('<td class="missing">N/A</td>')
                continue
            if difference:
                amount = abs(v)/magnitude
                rgb = (255, int(255-155*amount), int(255-155*amount)) if v >= 0 else (int(255-155*amount),int(255-105*amount),255)
            else:
                rgb = (int(245-155*v), int(250-125*v), int(255-65*v))
            color = f'rgb{rgb}'
            cells.append(f'<td style="background:{color}" title="layer {l}, suffix offset {n-3}: {v:.9f}">{v:+.4f}</td>' if difference
                         else f'<td style="background:{color}" title="layer {l}, suffix offset {n-3}: {v:.9f}">{v:.4f}</td>')
        rows.append('<tr><th>'+label+'</th>'+''.join(cells)+'</tr>')
    scale = f'Blue = negative, red = positive; symmetric scale ±{magnitude:.4f}.' if difference else 'Fixed scale: 0 = light, 1 = dark blue.'
    return f'<section><h2>{html.escape(title)}</h2><p>{scale} Highest state at top.</p><table><thead><tr><th>Hidden state</th><th>−3: question ?</th><th>−2: end</th><th>−1: assistant</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></section>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        manifest = json.loads((args.run/'manifest.json').read_text())
        require(manifest['identity']['n'] == 10, 'Expected ten examples')
        pairs, records, table = [], [], []
        bundled = [json.loads(s) for s in (Path(__file__).parent/'data/gsm8k_phi3_first20.jsonl').read_text().splitlines()][:10]
        for mode in (CURRENT, REFERENCE):
            require(len(list((args.run/mode).glob('sample_*.json'))) == 10, f'{mode}: incomplete or excess records')
        for row in bundled:
            mode_records = []
            for mode in (CURRENT, REFERENCE):
                stem = args.run/mode/f"sample_{row['source_index']:03d}"
                record = json.loads(stem.with_suffix('.json').read_text())
                require(hashlib.sha256(stem.with_suffix('.pt').read_bytes()).hexdigest() == record['tensor_sha256'], 'Tensor checksum')
                require(record['raw_question'] == row['query'] and record['source_index'] == row['source_index'], 'Bundled sample alignment')
                require(record['tiny_validation'] == manifest['identity']['tiny_validation'], 'Run type mismatch')
                mode_records.append(record)
            current, reference = mode_records
            pair = compare(current, reference)
            require(json.loads((args.run/f"sample_{row['source_index']:03d}_comparison.json").read_text()) == pair,
                    'Saved comparison differs from reconstructed comparison')
            pairs.append(pair)
            records.append(mode_records)
            item = {'source_index': row['source_index'], 'raw_question': row['query'],
                    'current_selected_tokens': len(current['selected_positions']),
                    'reference_selected_tokens': len(reference['selected_positions']),
                    'current_top_right': current['top_right_p_yes'], 'reference_top_right': reference['top_right_p_yes'],
                    'delta_top_right': pair['delta_top_right_p_yes'],
                    'current_naive_average': current['naive_average_p_yes'], 'reference_naive_average': reference['naive_average_p_yes'],
                    'delta_naive_average': pair['delta_naive_average_p_yes'],
                    'current_ic': current['ic'], 'reference_ic': reference['ic'], 'delta_ic': pair['delta_ic']}
            shared_delta = max(abs(v) for r in pair['delta_p_yes_layer_relative_token'] for v in r if v is not None)
            flags = []
            if abs(pair['delta_ic']) > .10:
                flags.append('IC shifts by more than 0.10 between modes')
            if shared_delta > .25:
                flags.append('A shared-suffix state shifts by more than 0.25')
            if any(r['top_right_p_yes'] <= .01 or r['top_right_p_yes'] >= .99 for r in mode_records):
                flags.append('Top-right probability is near saturation (<=0.01 or >=0.99)')
            if abs(pair['delta_top_right_p_yes']) < 1e-12 and abs(pair['delta_ic']) < 1e-12:
                flags.append('Modes have identical scores; inspect whether prompt contexts affect this example')
            item['diagnostics'] = '; '.join(flags) or 'No review flag'
            item['maximum_shared_probability_difference'] = shared_delta
            table.append(item)
        with (args.out/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
        current_mean = mean_matrix([p['current_aligned_p_yes'] for p in pairs])
        reference_mean = mean_matrix([p['reference_aligned_p_yes'] for p in pairs])
        difference_mean = mean_matrix([p['delta_p_yes_layer_relative_token'] for p in pairs])
        for name,m in [('average_current',current_mean),('average_reference',reference_mean),('difference_reference_minus_current',difference_mean)]:
            matrix_csv(args.out/(name+'.csv'),m)
        tiny = manifest['identity']['tiny_validation']
        status = 'CPU_PIPELINE_PASS_ONLY' if tiny else 'GPU_SMOKE_PASS'
        diagnostic = {'status': status, 'numerical_contracts': 'PASS', 'example_pairs': 10,
                      'mode_runs': 20, 'pretrained_gpu_verified': not tiny,
                      'difference_sign': 'REFERENCE minus CURRENT',
                      'suspicious_examples': [{'source_index':r['source_index'],'flags':r['diagnostics']}
                                              for r in table if r['diagnostics'] != 'No review flag'],
                      'interpretation': 'Flags request review, not failure. Scores need not agree. No AUROC or correctness claim.',
                      'heatmap_missing_column': 'Current mode has no -3 token; averages and differences keep it N/A.'}
        (args.out/'diagnostics.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
        header = '<tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in ['Example','Current IC','Reference IC','Δ IC','Δ top-right','Δ naive avg','Diagnostics'])+'</tr>'
        body = ''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in
                       [r['source_index'],f"{r['current_ic']:.6f}",f"{r['reference_ic']:.6f}",f"{r['delta_ic']:+.6f}",
                        f"{r['delta_top_right']:+.6f}",f"{r['delta_naive_average']:+.6f}",r['diagnostics']])+'</tr>' for r in table)
        details = ''.join('<details><summary>Example '+str(row['source_index'])+': '+html.escape(row['raw_question'])+'</summary><pre>'+html.escape(json.dumps(
                          [{'mode':r['mode'],'prompt':r['prompt'],'end_tokens':r['end_tokens'],
                            'selected_positions':r['selected_positions'],'selected_token_ids':r['selected_token_ids']} for r in rs],
                          indent=2,ensure_ascii=False))+'</pre></details>' for row,rs in zip(table,records))
        document = '<!doctype html><html><head><meta charset="utf-8"><title>MATH4995 dual-mode diagnostics</title><style>body{font:15px system-ui;margin:28px;color:#17243b}table{border-collapse:collapse;margin:15px 0}th,td{border:1px solid #cbd4df;padding:6px 10px;text-align:right}th{text-align:left}.missing{background:repeating-linear-gradient(45deg,#eee,#eee 4px,#fff 4px,#fff 8px);color:#555}.heatmaps{display:flex;gap:24px;flex-wrap:wrap}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:12px 0}h2{font-size:18px}p{max-width:1000px}</style></head><body><h1>MATH4995 dual-mode diagnostics</h1><p><strong>'+status+'</strong>. Ten identical GSM8K questions; differences are REFERENCE minus CURRENT. '+('Random tiny CPU model: these are validation fixtures, not pretrained-model findings. ' if tiny else '')+'No accuracy or AUROC inference is made.</p><p>Current has 2 selected tokens; reference has 3. Heatmaps align by suffix-relative position. The missing current −3 token stays N/A. IC/naive-average changes combine prompt-context changes and different token sets/normalizations.</p><table>'+header+body+'</table><div class="heatmaps">'+heatmap_table(current_mean,'Average P(YES): CURRENT_CODE_BEHAVIOR')+heatmap_table(reference_mean,'Average P(YES): PAPER_REFERENCE_BEHAVIOR')+heatmap_table(difference_mean,'Average difference on shared tokens',True)+'</div><h2>Per-example prompt and token evidence</h2>'+details+'</body></html>'
        (args.out/'analysis.html').write_text(document)
        print(status+': ten pairs validated; comparison.csv, analysis.html and heatmap CSVs written.')
    except (ValueError, KeyError, FileNotFoundError, TypeError) as error:
        (args.out/'diagnostics.json').write_text(json.dumps({'status':'FAIL','reason':str(error)},indent=2)+'\n')
        raise


if __name__ == '__main__':
    main()
