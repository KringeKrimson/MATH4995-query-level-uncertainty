"""Replay at most 20 saved authors matrices; no model inference or dataset-wide metrics."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'upstream'))
import numpy as np
from ql_uncertainty.internal_confidence import InternalConfidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=10, choices=range(10, 21))
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/reference_replay.json')
    args = parser.parse_args()
    records = [json.loads(s) for s in (ROOT / 'tests/fixtures/reproduction/authors_gsm8k_phi3_first20.jsonl').read_text().splitlines()][:args.n]
    inputs = [json.loads(s) for s in (ROOT / 'tests/fixtures/reproduction/gsm8k_phi3_first20.jsonl').read_text().splitlines()][:args.n]
    results = []
    for row, query in zip(records, inputs):
        assert row['query'] == query['query']
        matrix = np.array(row['query_probs'])[-3:]
        # Aggregator initialization without allocating an unnecessary model.
        ic = InternalConfidence.__new__(InternalConfidence)
        ic.layer_center_idx = None
        ic.token_center_idx = None
        ic.locality_w = 1.0
        score = float(ic.aggreagate(matrix))
        lw = np.exp(-np.arange(matrix.shape[1]-1, -1, -1)**2)
        tw = np.exp(-np.arange(2, -1, -1)**2)
        expected = float(np.sum(matrix * (lw/lw.sum()) * (tw/tw.sum())[:, None]))
        assert abs(score - expected) < 1e-12
        assert abs(row['confidence'] - matrix[-1, -1]) < 1e-12
        results.append({'source_index': row['source_index'], 'query': row['query'],
                        'p_yes_final': float(matrix[-1, -1]), 'internal_confidence': score,
                        'authors_label': query['label']})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'mode': 'saved_reference_replay_not_new_inference',
                                    'last_k_token': 3, 'locality_w': 1.0,
                                    'completed': len(results), 'results': results}, indent=2)+'\n')
    print(f'Passed: {len(results)} saved matrices, exact independent aggregation and query alignment.')


if __name__ == '__main__':
    main()
