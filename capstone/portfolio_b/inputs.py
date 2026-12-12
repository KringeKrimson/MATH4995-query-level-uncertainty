"""Read immutable sources and verify the original scores before building analysis inputs."""
import ast
from collections import Counter
from contextlib import nullcontext
import csv
import gzip
import hashlib
import json
from math import fsum
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from .statistics import (TOL, cluster_codes, draw_method, ordered_groups, rank_auc, require,
                         weighted_auc, weights)

RELEASE_TIER = 'Released-artifact retrospective'
CAPTURE_TIER = 'Capstone-capture retrospective'
UPSTREAM_SHA = '5c15b32a6f9f36688098d0a749cb68bad11e9f23'
RELEASE_SHA = '450e7712dd880b165a0de4e20d8bb5476d28e4d2'
PHASE5 = Path('capstone/phase5/evidence')
MODELS = {
    'phi': ('phi-3-mini-4k-instruct', 'Phi', 3, 33),
    'llama': ('llama-3.1-8b-instruct', 'Llama', 6, 33),
    'qwen14': ('qwen2.5-14b-instruct', 'Qwen-14B', 6, 49),
}
TASKS = {'trivia_qa': 'TriviaQA', 'sciq': 'SciQ', 'gsm8k': 'GSM8K'}
PUBLISHED = {
    'phi': [(64.9, 64.1, 64.7), (61.3, 57.5, 60.7), (53.3, 50.5, 53.9)],
    'llama': [(55.4, 65.9, 68.7), (58.4, 57.9, 58.1), (52.6, 61.3, 65.7)],
    'qwen14': [(67.8, 67.0, 71.9), (60.0, 59.5, 62.6), (55.0, 64.0, 66.8)],
}
CAPTURES = {
    'phi': dict(model='Phi', entries=33, tokens=3, positives=940, development=500,
                manifest='capstone/phase3/cohort_manifest_v1.json',
                evidence='capstone/phase33/evidence/test_summary.json',
                unsealed='outputs/phase33-execution-2026-10-24/unsealed-test2000',
                lock='capstone/phase32/test_workflow/code_analysis_lock_v1.json',
                scalar='outputs/phase33-execution-2026-10-24/heldout-analysis/per_example.csv',
                npz='outputs/phase33-execution-2026-10-24/heldout-analysis/plot_arrays.npz',
                dev='outputs/phase32-execution-2026-10-24/independent-analysis/per_example.csv',
                weight_receipt='capstone/phase33/evidence/independent_supplement.json',
                unseal_status='AUTHORIZED_TEST2000_UNSEAL_SCIENTIFIC_VALIDATION_PASS'),
    'qwen3': dict(model='Qwen-3B', entries=37, tokens=6, positives=742, development=100,
                  manifest='capstone/phase4b/cohort_manifest_v1.json',
                  evidence='capstone/phase4d/evidence/summary.json',
                  unsealed='outputs/phase4d-execution-2026-10-27/local-unsealed',
                  lock='capstone/phase4b/analysis_lock_v1.json',
                  scalar='outputs/phase4d-execution-2026-10-27/analysis/per_example.csv',
                  dev='outputs/phase4c-execution-2026-10-26/independent-analysis/per_example.jsonl',
                  weight_receipt='capstone/phase4b/evidence/positional_weights.json',
                  unseal_status='QWEN_TEST2000_LOCAL_UNSEAL_ALL_RECORD_SCIENTIFIC_AUDIT_PASS'),
}
EVALUATOR_KEYS = dict(primary_correct='primary_rouge_correct', strict_alias_correct='strict_alias_em_correct',
                      max_alias_rouge_correct='max_alias_rouge_correct')
READOUTS = ('R0', 'R2')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def read_lines(path):
    if path.suffix == '.gz':
        stream = gzip.open(path, 'rt', encoding='utf-8')
    else:
        stream = path.open(encoding='utf-8')
    with stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    require(rows, f'No rows available for {path.name}')
    with path.open('w', encoding='utf-8', newline='') as stream:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()


class SourceLedger:
    def __init__(self, workspace):
        self.workspace = workspace
        self.files = {}

    def record(self, path, expected=None, verified_digest=None):
        digest = sha(path) if verified_digest is None else verified_digest
        if expected is not None:
            require(digest == expected, f'SHA-256 check failed for {path.name}')
        key = str(path.relative_to(self.workspace))
        require(key not in self.files or self.files[key] == digest, f'Input changed during read: {path.name}')
        self.files[key] = digest
        return digest


def score_checks(labels, scores, expected):
    agreement = {}
    counts = np.ones((1, len(labels)), dtype=np.int32)
    for name, score in scores.items():
        point = rank_auc(labels, score)
        grouped, ties = weighted_auc(labels, ordered_groups(score), counts)
        require(abs(point - grouped[0]) <= TOL and abs(point - expected[name]) <= TOL,
                f'Original {name} AUROC reconstruction disagrees with reference')
        agreement[name] = dict(auroc=float(point), expected=float(expected[name]),
                               pn_tie_fraction=float(ties[0]))
    return agreement


def dup_summary(keys, labels, grid, n_test):
    first = {}
    differences = {'repeated_rows': 0, 'differing_binary_labels': 0, 'differing_grids': 0}
    for i, key in enumerate(keys):
        leader = first.setdefault(key, i)
        if leader != i:
            differences['repeated_rows'] += 1
            differences['differing_binary_labels'] += int(labels[leader] != labels[i])
            differences['differing_grids'] += int(not np.array_equal(grid[leader], grid[i]))
    cluster = cluster_codes(keys[:n_test])
    return cluster, dict(**differences, analysis_question_clusters=int(cluster.max()) + 1,
                         dev_evaluation_shared_question_strings=len(set(keys[:n_test]) & set(keys[n_test:])))


def release_gate(evidence, ledger, source_manifest, anchors, model_key, task):
    model, display, k, entries = MODELS[model_key]
    stem = f'{task}_layer_p_yes_{model}'
    cache = evidence / 'hf-compact' / f'{stem}.jsonl.gz'
    labels_path = evidence / 'hf/label' / f'updated_{task}_{model}.json'
    summary_path = cache.with_name(stem + '-summary.json')
    source_hashes = {path.name: ledger.record(path, source_manifest[str(path.relative_to(evidence))])
                     for path in (cache, labels_path, summary_path)}
    summary = load_json(summary_path)
    require(summary['path'] == f'data/{stem}.json' and summary['bytes'] == summary['expected_bytes'],
            'Pinned release provenance mismatch')
    labels = read_lines(labels_path)
    score_rows = read_lines(cache)
    n = len(score_rows)
    test_n = n - 1000
    expected_rows = 5000 if task == 'gsm8k' else 10_000
    expected_label_n = 11_000 if task == 'trivia_qa' and model_key in ('phi', 'qwen14') else expected_rows
    anomaly = model_key == 'phi' and task == 'sciq'
    require(len(labels) == expected_label_n and n == summary['rows'] == (1250 if anomaly else expected_rows),
            'Released source row counts mismatch')
    require(all(type(row['label']) in (int, float, bool) and row['label'] in (0, 1) for row in labels),
            'Released labels must be binary')
    y = np.array([row['label'] for row in labels[:n]], dtype=bool)
    require(0 < y[:test_n].sum() < test_n, 'Released evaluation missing one label class')
    queries = [row['query'] for row in score_rows]
    require(all(isinstance(q, str) and q == label['query'] for q, label in zip(queries, labels)),
            'Released literal query alignment mismatch')
    suffixes = [tuple(row['query_tokens']) for row in score_rows]
    require(all(len(suffix) == k and all(isinstance(t, str) for t in suffix) for suffix in suffixes),
            'Released token suffix shape mismatch')
    hist = Counter(suffixes)
    head = summary['head'][0]
    require(suffixes[0] == tuple(head['query_tokens_last'][-k:]), 'Released first suffix mismatch')
    require(all(hist[ast.literal_eval(suffix)] == count for suffix, count in summary['tail_tokens'].items()),
            'Released suffix counts mismatch')
    native = np.asarray([row['query_probs'] for row in score_rows], dtype=np.float64)
    require(native.shape == (n, k, entries) and np.isfinite(native).all() and
            np.all((native >= 0) & (native <= 1)), 'Released probability tensor shape or range mismatch')
    require(native[0, -1, -1] == head['p_last'], 'Release orientation anchor mismatch')
    confidence = np.array([row['confidence'] for row in score_rows], dtype=float)
    mismatch = (~np.isfinite(confidence)) | (confidence != native[:, -1, -1])
    clusters, duplicates = dup_summary(queries, y, native, test_n)
    layer, token = weights(entries), weights(k)
    test = native[:test_n]
    original = {
        'top_right': test[:, -1, -1],
        'naive_avg': test.mean(axis=1).mean(axis=1),
        'ic': np.sum((test * layer) * token[:, None], axis=(1, 2)),
    }
    anchor = {value['method']: value['auroc'] / 100 for value in anchors
              if value['dataset'] == task and value['model'] == model}
    # The earlier audit flattened the retained grid for its naive mean. The
    # upstream script reduces the token axis first. Both are published controls.
    audit_naive = test.mean(axis=(1, 2))
    agreement = score_checks(y[:test_n], dict(original, naive_avg=audit_naive), anchor)
    published = PUBLISHED[model_key][list(TASKS).index(task)]
    upstream_naive = float(rank_auc(y[:test_n], original['naive_avg']))
    require(tuple(round(point * 100, 1) for point in (agreement['top_right']['auroc'], upstream_naive,
                                                       agreement['ic']['auroc'])) == published and
            tuple(round(value['auroc'] * 100, 1) for value in agreement.values()) == published,
            'Published Table 1 replay mismatch')
    naive_rounding_error = float(np.max(np.abs(original['naive_avg'] - audit_naive)))
    require(naive_rounding_error <= 2 * np.finfo(float).eps, 'Unexplained naive mean score discrepancy')
    naive_arithmetic = dict(upstream_naive_auc=upstream_naive, audit_flattened_naive_auc=agreement['naive_avg']['auroc'],
                            delta_upstream_minus_audit=upstream_naive - agreement['naive_avg']['auroc'],
                            max_abs_score_error=naive_rounding_error,
                            n_scores_different=int(np.count_nonzero(original['naive_avg'] != audit_naive)),
                            n_changed_midranks=int(np.count_nonzero(_rank_difference(original['naive_avg'], audit_naive))),
                            both_match_table1=True)
    # Audit all anchors with an independent, stable scalar reduction, without changing source ties.
    layer_list, token_list = layer.tolist(), token.tolist()
    independent_ic = np.array([fsum(p * l * t for row, t in zip(grid.tolist(), token_list)
                                    for p, l in zip(row, layer_list)) for grid in test])
    independent_naive = np.array([fsum(grid.ravel().tolist()) / (entries * k) for grid in test])
    alternate = {'ic': independent_ic, 'naive_avg': independent_naive}
    reductions = {key: dict(max_abs_score_error=float(np.max(np.abs(value - original[key]))),
                            delta_auc=float(rank_auc(y[:test_n], value) - agreement[key]['auroc']))
                  for key, value in alternate.items()}
    for key, value in reductions.items():
        require(value['max_abs_score_error'] <= TOL, 'Independent release scalar reduction failed')
        value['rank_changed_under_scalar_rounding'] = int(np.count_nonzero(
            # Different exact midranks expose changed order or tie membership without pairwise allocation.
            _rank_difference(original[key], alternate[key])))
    receipt = dict(cohort=f'release_{model_key}_{task}', tier=RELEASE_TIER, label=f'{display} · {TASKS[task]}',
                   model=model, task=task, anomalous=anomaly, source_label_rows=len(labels), source_score_rows=n,
                   evaluation_rows=test_n, development_rows=1000, positives=int(y[:test_n].sum()),
                   negatives=test_n - int(y[:test_n].sum()), input_shape=[n, k, entries],
                   orientation='question, token, returned entry', source_hashes=source_hashes,
                   upstream_probability_sha256_from_audit=summary['sha256'], confidence_mismatches=int(mismatch.sum()),
                   raw_query_alignment=True, suffix_anchor_checks=True, duplicate_audit=duplicates,
                   resampling=draw_method(clusters), weights={'layer': layer.tolist(), 'token': token.tolist()},
                   replay=agreement, published_reference=published, independent_reduction=reductions,
                   naive_source_vs_audit_arithmetic=naive_arithmetic)
    return receipt, dict(labels=y[:test_n], cluster=clusters, grid_Raw=np.ascontiguousarray(test.transpose(0, 2, 1)),
                         I_Raw=original['ic'])


def _rank_difference(a, b):
    from .statistics import doubled_midranks
    return doubled_midranks(a) != doubled_midranks(b)


def capture_gate(repo, ledger, pinned, model_key):
    import torch
    from capstone.extension_g.checkpoints import load_record
    from capstone.phase32.verify_analysis import pair_bootstrap
    from capstone.triviaqa.workflow import question_key
    from capstone.triviaqa_v2.evaluation import evaluate_answer

    cfg = CAPTURES[model_key]
    torch.set_num_threads(1)
    entries, tokens = cfg['entries'], cfg['tokens']
    unsealed = repo / cfg['unsealed']
    receipt_path = unsealed / 'validated_unseal_receipt.json'
    source_hashes = {key: ledger.record(repo / cfg[key], pinned.get(cfg[key]))
                     for key in ('manifest', 'evidence', 'scalar', 'weight_receipt', 'lock')}
    source_hashes['unseal_receipt'] = ledger.record(receipt_path)
    receipt = load_json(receipt_path)
    require(receipt['status'] == cfg['unseal_status'] and receipt['records'] == 2000,
            'Historical unseal receipt failed')
    frozen = load_json(repo / cfg['evidence'])
    require(receipt['analysis_lock_sha256'] == frozen['analysis_lock_sha256'] == source_hashes['lock'],
            'Historical analysis lock mismatch')
    manifest = load_json(repo / cfg['manifest'])
    members = [r for r in manifest['assignments'] if r['partition'] == 'sealed_test']
    test_ids = [r['question_id'] for r in members]
    scalar = read_csv(repo / cfg['scalar'])
    require(test_ids == [r['question_id'] for r in scalar] and len(set(test_ids)) == len(test_ids) == 2000,
            'Capstone held-out scalar order or IDs mismatch')
    require({x.name for x in (unsealed / 'records').iterdir()} == set(test_ids), 'Record membership mismatch')
    targets = {key: np.array([int(row[key]) for row in scalar], dtype=np.int8) for key in EVALUATOR_KEYS}
    require(all(np.all((value == 0) | (value == 1)) for value in targets.values()), 'Invalid capstone label')
    y = targets['primary_correct'].astype(bool)
    require(int(y.sum()) == cfg['positives'] and len(y) == 2000, 'Capstone label count mismatch')
    require(np.all(targets['max_alias_rouge_correct'] >= y), 'Alias evaluator inclusion violated')
    clusters = cluster_codes([r.get('component_id', r['question_sha256']) for r in members])
    layer, token = weights(entries), weights(tokens)
    weight_receipt = load_json(repo / cfg['weight_receipt'])
    if model_key == 'phi':
        weight_receipt = weight_receipt['attenuation']
    require(max(np.max(np.abs(layer - weight_receipt['layer_weights'])),
                np.max(np.abs(token - weight_receipt['token_weights']))) <= 1e-15, 'Archived weights mismatch')
    if 'npz' in cfg:
        source_hashes['npz'] = ledger.record(repo / cfg['npz'], pinned[cfg['npz']])
    old_npz = np.load(repo / cfg['npz'], allow_pickle=False) if 'npz' in cfg else nullcontext(None)
    arrays = {v: np.empty((len(y), entries, tokens), dtype=np.float32) for v in READOUTS}
    contrasts = ('ic', 'naive_average', 'top_right')
    saved = {v: {name: np.empty(len(y)) for name in contrasts} for v in READOUTS}
    maxima = Counter()
    with old_npz as cached:
        cache_grids = {v: cached[f'{v}_p_yes'] for v in READOUTS} if cached is not None else {}
        if cached is not None:
            require(np.array_equal(cached['labels'], y), 'Phi NPZ primary label order mismatch')
        for i, member in enumerate(members):
            qid = member['question_id']
            record, tensors = load_record(unsealed, qid)
            folder = unsealed / 'records' / qid
            ledger.record(folder / 'record.json')
            ledger.record(folder / 'states.pt', verified_digest=record['tensor_sha256'])
            require(all(record.get(k) == v for k, v in member.items()) and
                    question_key(record['question']) == member['question_sha256'],
                    f'Capstone record at position {i} does not match manifest')
            recalc = evaluate_answer(record['generated_answer'], record)
            require(recalc == record['evaluation'] and record['correct'] == int(y[i]),
                    f'Frozen evaluator failed at position {i}')
            for key, original in EVALUATOR_KEYS.items():
                require(targets[key][i] == recalc[original], f'Scalar evaluator label mismatch at position {i}')
            for v in READOUTS:
                probability = tensors[f'{v}_p_yes'].numpy()
                require(probability.shape == (entries, tokens) and probability.dtype == np.float32 and
                        np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1)),
                        'Scientific probability shape, dtype or range mismatch')
                if v in cache_grids:
                    require(np.array_equal(probability.view(np.uint32), cache_grids[v][i].view(np.uint32)),
                            'Authenticated Phi probability matrix differs from the aligned NPZ')
                arrays[v][i] = probability
                for name in contrasts:
                    value = record['scientific_scores'][v][name]
                    saved[v][name][i] = value
                    csv_key = f'{v}_{name}'
                    if csv_key in scalar[i]:
                        maxima['record_csv'] = max(maxima['record_csv'], abs(value - float(scalar[i][csv_key])))
                if model_key == 'qwen3':
                    score = record['scientific_scores'][v]
                    maxima['record_csv'] = max(maxima['record_csv'], abs(score['intermediate_only'] -
                                                                       float(scalar[i][f'{v}_intermediate'])))
                    f = fsum(float(p) * float(t) for p, t in zip(probability[-1], token))
                    maxima['record_shared_final'] = max(maxima['record_shared_final'],
                                                        abs(layer[-1] * f - score['shared_final']))
            del tensors
    require(np.array_equal(arrays['R0'][:, -1].view(np.uint32), arrays['R2'][:, -1].view(np.uint32)),
            'Shared final row is not bitwise invariant')
    lambda_rows = read_csv(repo / PHASE5 / 'lambda.csv')
    lambda_zero, = [r for r in lambda_rows if r['model'] == ('Phi' if model_key == 'phi' else 'Qwen') and
                    float(r['final_mass']) == 0]
    reference_aucs = ({r['variant']: {name: r[f'{name}_auroc'] for name in contrasts} for r in frozen['methods']}
                      if model_key == 'phi' else
                      {v: {name: frozen['methods'][name][f'{v}_auroc'] for name in contrasts} for v in READOUTS})
    results, packed = {}, dict(labels=y, cluster=clusters, **{k: val for k, val in targets.items() if k != 'primary_correct'})
    for v in READOUTS:
        grid = arrays[v].astype(float)
        replay = {'ic': np.sum(grid * layer[:, None] * token, axis=(1, 2)),
                  'naive_average': np.mean(grid, axis=(1, 2)), 'top_right': grid[:, -1, -1]}
        for key in contrasts:
            maxima[key] = max(maxima[key], float(np.max(np.abs(replay[key] - saved[v][key]))))
            require(not _rank_difference(replay[key], saved[v][key]).any(),
                    f'Archived {v} {key} ordering or tie membership changed')
        phase5_j = np.sum(grid[:, :-1] * layer[None, :-1, None] * token[None, None, :],
                          axis=(1, 2)) / layer[:-1].sum()
        j = phase5_j if model_key == 'phi' else np.array([float(r[f'{v}_intermediate']) for r in scalar])
        maxima['intermediate'] = max(maxima['intermediate'], float(np.max(np.abs(j - phase5_j))))
        require(not _rank_difference(j, phase5_j).any(), 'Archived intermediate ordering or ties changed')
        packed.update({f'grid_{v}': arrays[v], f'I_{v}': saved[v]['ic'], f'J_{v}': j})
        results[v] = score_checks(y, dict(**saved[v], J=j),
                                  dict(**reference_aucs[v], J=float(lambda_zero[f'{v}_auroc'])))
        mass = (layer[:, None] * token).ravel().tolist()
        independent_ic = np.array([fsum(p * w for p, w in zip(row, mass)) for row in grid.reshape(len(y), -1).tolist()])
        maxima['scalar_ic'] = max(maxima['scalar_ic'], float(np.max(np.abs(independent_ic - saved[v]['ic']))))
    require(max(maxima.values()) <= TOL, 'Capstone independent score reconstruction tolerance exceeded')
    historical = frozen['primary_R2_minus_R0']
    replay_ci = pair_bootstrap(y, packed['I_R0'], packed['I_R2'])
    observed = results['R2']['ic']['auroc'] - results['R0']['ic']['auroc']
    require(np.allclose(replay_ci, historical['interval95'], rtol=0, atol=TOL) and
            abs(observed - historical['estimate']) <= TOL, 'Frozen primary paired estimate or CI mismatch')
    return (dict(cohort=f'capture_{model_key}', tier=CAPTURE_TIER, label=f"{cfg['model']} · TriviaQA",
                 model=cfg['model'], task='trivia_qa', anomalous=False, evaluation_rows=len(y),
                 positives=int(y.sum()), negatives=int((~y).sum()), input_shape=[len(y), entries, tokens],
                 orientation='question, returned entry, token', source_hashes=source_hashes,
                 weights={'layer': layer.tolist(), 'token': token.tolist()},
                 analysis_question_clusters=int(clusters.max()) + 1, resampling=draw_method(clusters),
                 exact_manifest_and_tensor_alignment=True, all_cached_evaluations_recomputed=True,
                 label_counts={'primary': int(y.sum()), **{k: int(v.sum()) for k, v in targets.items()}},
                 shared_final_bitwise=True, reconstruction_maxima=dict(maxima),
                 replay=results, historical_primary=dict(point=observed, interval95=replay_ci,
                                                          replicates=10000, seed=4995)), packed)


def validate(workspace, repo, out):
    audit = workspace / '.audit'
    evidence = audit / 'evidence'
    require(git(audit / 'repository', 'rev-parse', 'HEAD') == UPSTREAM_SHA, 'Audited source revision mismatch')
    require(load_json(evidence / 'hf-metadata.json')['sha'] == RELEASE_SHA, 'Hugging Face revision mismatch')
    source_manifest = {row['path']: row['sha256'] for row in load_json(evidence / 'evidence-manifest.json')}
    anchors = load_json(evidence / 'recomputed-metrics.json')['results']
    pinned = load_json(repo / PHASE5 / 'summary.json')['unchanged_frozen_input_hashes']
    ledger = SourceLedger(workspace)
    for name in git(repo, 'ls-files', '-z').split('\0'):
        if name and not name.startswith('capstone/portfolio_b/'):
            ledger.record(repo / name, pinned.get(name))
    for name, digest in pinned.items():
        ledger.record(repo / name, digest)
    for name in ('evidence-manifest.json', 'recomputed-metrics.json', 'hf-metadata.json',
                 'paper-page-07.txt', 'score-artifacts-summary.json'):
        ledger.record(evidence / name, source_manifest.get(name))
    for path in ('inspect_score_artifacts.py', 'repository/eval_ql_uncertainty/run_ic.py',
                 'repository/ql_uncertainty/internal_confidence.py'):
        ledger.record(audit / path)
    ledger.record(workspace / 'PORTFOLIO_B_IMPLEMENTATION_SPEC.md')
    gates = [(f'release_{model}_{task}', RELEASE_TIER,
              lambda model=model, task=task: release_gate(evidence, ledger, source_manifest, anchors, model, task))
             for model in MODELS for task in TASKS]
    gates += [(f'capture_{model}', CAPTURE_TIER, lambda model=model: capture_gate(repo, ledger, pinned, model))
              for model in CAPTURES]
    validation = []
    for name, tier, gate in gates:
        started = perf_counter()
        try:
            receipt, arrays = gate()
        except (ValueError, KeyError, OSError, TypeError, RuntimeError) as error:
            receipt = dict(cohort=name, tier=tier, status='blocked', error_type=type(error).__name__, error=str(error))
            print(f'{name}: blocked ({error})', flush=True)
        else:
            path = out / 'private' / f'{name}_validated.npz'
            np.savez(path, **arrays)
            receipt.update(status='pass', validated_cache_sha256=sha(path))
            print(f"{name}: passed with {receipt['evaluation_rows']} questions", flush=True)
        receipt['seconds'] = perf_counter() - started
        validation.append(receipt)
    write_json(out / 'private/source_integrity.json', ledger.files)
    write_json(out / 'validation.json', dict(status='pass' if all(r['status'] == 'pass' for r in validation) else 'blocked',
                                             upstream_sha=UPSTREAM_SHA, release_sha=RELEASE_SHA,
                                             prior_frozen_hashes_verified=len(pinned), cohorts=validation))
    return validation


def validated_data(out):
    gate = load_json(out / 'validation.json')
    for entry in gate['cohorts']:
        if entry['status'] == 'pass':
            path = out / 'private' / f"{entry['cohort']}_validated.npz"
            require(sha(path) == entry['validated_cache_sha256'], 'Validated cache changed after source gate')
            with np.load(path, allow_pickle=False) as data:
                yield entry, dict(data)
