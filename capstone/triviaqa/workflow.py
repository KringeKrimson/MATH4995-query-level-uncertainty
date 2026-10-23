"""Separate, bounded baseline pilot. No normalization variants or held-out study."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import shutil
import string
import subprocess
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT/'capstone/kaggle')]
from support import checkpoint_zip, export_readout_context, sha, snapshot_sources, write_json


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def canonical_question(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in text).split())


def question_key(text):
    return hashlib.sha256(canonical_question(text).encode()).hexdigest()


def normalize_answer(text):
    # TriviaQA's official evaluator: punctuation becomes spaces, not deletion.
    text = text.replace('_', ' ').lower()
    punctuation = set(string.punctuation + '‘’´`')
    text = ''.join(' ' if c in punctuation else c for c in text)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def label_answer(answer, row):
    normalized = normalize_answer(answer)
    gold = {normalize_answer(a) for a in row['aliases'] + row['normalized_aliases']}
    gold.discard('')
    return int(bool(normalized) and normalized in gold)


def cohort(rows, cfg):
    excluded = {question_key(x['query']) for x in cfg['assessment_examples']}
    excluded |= {question_key(x['question']) for x in cfg['answer_examples']}
    seen_ids, seen_questions, unique = set(), set(), []
    # Deterministic source order breaks duplicate ties before seeded selection.
    for row in rows:
        key = question_key(row['question'])
        qid = row['question_id']
        if not canonical_question(row['question']) or key in excluded or qid in seen_ids or key in seen_questions:
            continue
        seen_ids.add(qid); seen_questions.add(key)
        answer = row['answer']
        aliases = answer['aliases']
        normalized_aliases = answer['normalized_aliases']
        if not any(normalize_answer(a) for a in aliases + normalized_aliases):
            raise ValueError('Missing official answer aliases: '+qid)
        unique.append({'question_id': qid, 'question': row['question'],
                       'question_sha256': key, 'aliases': aliases,
                       'normalized_aliases': normalized_aliases,
                       'canonical_answer': answer['value'], 'partition': 'debug_only'})
    seed = cfg['dataset']['selection_seed']
    unique.sort(key=lambda r: hashlib.sha256((seed+':'+r['question_sha256']).encode()).hexdigest())
    selected = unique[:cfg['max_queries']]
    if len(selected) != cfg['max_queries']:
        raise ValueError('Not enough unique debugging questions')
    return selected


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if (cfg['role'] != 'debug_only' or not 1 <= cfg['max_queries'] <= 50 or
            cfg['last_k_token'] != 3 or cfg['locality_w'] != 1.0 or
            cfg['dtype'] != 'float16' or cfg['attention'] != 'eager' or
            cfg['yes_no_ids'] != [3869, 1939] or
            not 1 <= cfg['chunk_size'] <= cfg['max_queries'] or
            len(cfg['assessment_examples']) != 2 or len(cfg['answer_examples']) != 2 or
            cfg['assessment_policy'] != 'REFERENCE_POSITION_RECONSTRUCTION_WITH_TWO_EXAMPLES' or
            cfg['label_policy'] != 'whole_answer_normalized_exact_match_any_official_alias'):
        raise ValueError('This workflow is restricted to the declared baseline debugging pilot')
    if cfg['answer_generation'] != {'do_sample': False, 'num_beams': 1,
                                    'max_new_tokens': 64, 'use_cache': True,
                                    'eos_token_id': [32000, 32001, 32007]}:
        raise ValueError('Greedy answer protocol changed')
    if (cfg['bootstrap']['confidence'] != 0.95 or cfg['bootstrap']['replicates'] != 2000 or
            cfg['bootstrap']['method'] != 'paired_class_stratified_query_percentile'):
        raise ValueError('Declared bootstrap protocol changed')
    return cfg


def prepare(args, cfg):
    import pyarrow.parquet as pq
    rows = pq.read_table(args.parquet, columns=['question_id', 'question', 'answer']).to_pylist()
    selected = cohort(rows, cfg)
    authors = {question_key(r['query']): r for r in read_jsonl(args.authors)}
    for row in selected:
        old = authors.get(row['question_sha256'])
        row['released_authors_label_provenance_only'] = old['label'] if old else None
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.out/'debug20.jsonl'
    data.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in selected))
    write_json(args.out/'cohort_manifest.json', {
        'dataset': cfg['dataset'], 'parquet_sha256': sha(args.parquet),
        'authors_dataset_revision': '450e7712dd880b165a0de4e20d8bb5476d28e4d2',
        'authors_file_sha256': sha(args.authors), 'cohort_sha256': sha(data),
        'source_rows': len(rows), 'selected': len(selected),
        'question_ids': [r['question_id'] for r in selected],
        'question_hashes_exclude_from_future_research': [r['question_sha256'] for r in selected],
        'deduplication': 'First source occurrence; unique question ID and NFKC/casefold/alphanumeric question',
        'future_study': 'No reference/development/test partition created or inspected; validation split is exploratory.'})


def prompts(tokenizer, question, cfg):
    from ql_uncertainty.utils import create_prompt, last_index
    from ql_uncertainty.prompt import create_qa_prompt
    messages = create_prompt(question, cfg['assessment_examples'])
    suffix = ' </Question>'
    if not messages[-1]['content'].endswith(suffix):
        raise ValueError('Authors prompt serialization changed')
    messages[-1]['content'] = messages[-1]['content'][:-len(suffix)]
    assessment = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer_messages = create_qa_prompt(question, cfg['answer_examples'])
    answer = tokenizer.apply_chat_template(answer_messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(assessment, truncation=False)['input_ids']
    tokens = tokenizer.convert_ids_to_tokens(ids)
    retained_start = last_index(tokens, 'Question')+2
    targets = [tokenizer.encode(w, add_special_tokens=False) for w in ['Yes', 'No']]
    if targets != [[3869], [1939]] or [tokenizer.decode(t).strip() for t in targets] != ['Yes', 'No']:
        raise ValueError('Yes/No encoding')
    if tokenizer.pad_token_id != 32000:
        raise ValueError('Pinned generation padding token')
    if tokens[-2:] != ['<|end|>', '<|assistant|>'] or len(ids)-retained_start < 3:
        raise ValueError('Three-token selection or suffix mismatch')
    if ids != tokenizer(assessment, truncation=True)['input_ids']:
        raise ValueError('Assessment truncation')
    answer_ids = tokenizer(answer, truncation=False)['input_ids']
    if len(ids) > 4096 or len(answer_ids)+cfg['answer_generation']['max_new_tokens'] > 4096:
        raise ValueError('Prompt exceeds pinned context budget; do not truncate')
    return {'assessment_messages': messages, 'assessment_prompt': assessment,
            'assessment_input_ids': ids, 'assessment_tokens': tokens,
            'selected_positions': list(range(len(ids)-3, len(ids))),
            'selected_relative_positions': [-3, -2, -1],
            'selected_tokens': tokens[-3:], 'selected_token_ids': ids[-3:],
            'retained_start': retained_start, 'answer_messages': answer_messages,
            'answer_prompt': answer, 'answer_input_ids': answer_ids}


def score(model, tokenizer, prompt, expected_layers=33):
    import numpy as np
    import torch
    from ql_uncertainty.internal_confidence import InternalConfidence, compute_positional_attention
    hidden, logits, probabilities = [], [], []

    def observe(module, inputs, output):
        hidden.append(inputs[0][:, -3:, :].detach().cpu().clone())
        selected = output[0, -3:, :][:, [3869, 1939]]
        logits.append(selected.detach().cpu().clone())
        probabilities.append(torch.softmax(selected, dim=-1)[:, 0].tolist())

    handle = model.lm_head.register_forward_hook(observe)
    try:
        value = float(InternalConfidence(model, tokenizer, [[3869], [1939]], locality_w=1.0)
                      .estimate(prompt, 3))
    finally:
        handle.remove()
    states, readouts = torch.stack(hidden), torch.stack(logits)
    if readouts.shape != (expected_layers, 3, 2) or states.shape[:3] != (expected_layers, 1, 3):
        raise ValueError('Returned-state/readout dimensions')
    # Capture the original-dtype/device softmax, exactly as in Phase 1.5.
    p = np.asarray(probabilities, dtype=float)
    lw = compute_positional_attention(expected_layers, expected_layers-1, w=1.0)
    tw = compute_positional_attention(3, 2, w=1.0)
    rebuilt = float(np.sum(p*lw[:, None]*tw[None, :]))
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('Probability contract')
    if abs(lw.sum()-1) > 1e-12 or abs(tw.sum()-1) > 1e-12 or abs(value-rebuilt) > 1e-12:
        raise ValueError('Original IC independent reconstruction')
    if not torch.isfinite(states).all() or not torch.isfinite(readouts).all():
        raise ValueError('Nonfinite readout artifacts')
    # Storage diagnostics only: no state division, new projection or variant score.
    mean_square = states.float().square().mean(dim=-1)
    rms = torch.sqrt(mean_square+model.config.rms_norm_eps)
    return {'top_right': float(p[-1, -1]), 'naive_average': float(p.mean()), 'ic': value,
            'reconstructed_ic': rebuilt, 'p_yes_layer_selected': p.tolist(),
            'layer_weights': lw.tolist(), 'token_weights': tw.tolist(),
            'layer_indices': list(range(expected_layers))}, {
                'hidden_selected': states, 'yes_no_logits_selected': readouts,
                'p_yes_layer_selected': torch.tensor(p),
                'selected_state_mean_square_fp32': mean_square,
                'selected_state_rms_with_epsilon_fp32': rms,
                'raw_yes_minus_no_margins': readouts[:, :, 0].float()-readouts[:, :, 1].float()}


def valid_saved(stem):
    record_path = stem.with_suffix('.json')
    if not record_path.exists():
        return None
    record = json.loads(record_path.read_text())
    tensor_path = stem.with_suffix('.pt')
    if not tensor_path.exists() or sha(tensor_path) != record['tensor_sha256']:
        raise ValueError('Corrupt checkpoint; preserve and investigate: '+str(stem))
    return record


def validate_record(record, tensors, epsilon, layers=33, width=3072):
    """Independent stored-artifact checks; defaults require the real Phi dimensions."""
    import numpy as np
    import torch
    p = np.asarray(record['p_yes_layer_selected'], dtype=float)
    if p.shape != (layers, 3) or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('Saved selected probability matrix')
    if not all(math.isfinite(record[k]) for k in ['ic','reconstructed_ic','top_right','naive_average']):
        raise ValueError('Nonfinite saved score')
    if record['layer_indices'] != list(range(layers)):
        raise ValueError('Saved returned-state indexing')
    rebuilt_weights = []
    for key, length in [('layer_weights', layers), ('token_weights', 3)]:
        expected = [math.exp(-(length-1-i)**2) for i in range(length)]
        expected = [v/sum(expected) for v in expected]
        actual = record[key]
        if len(actual) != length or any(not math.isfinite(a) or abs(a-b)>1e-12 for a,b in zip(actual,expected)):
            raise ValueError('Saved attenuation weights')
        rebuilt_weights.append(np.asarray(expected))
    rebuilt = float(np.sum(p*rebuilt_weights[0][:, None]*rebuilt_weights[1][None, :]))
    if (abs(rebuilt-record['ic'])>1e-12 or abs(rebuilt-record['reconstructed_ic'])>1e-12 or
            abs(p[-1,-1]-record['top_right'])>1e-12 or abs(p.mean()-record['naive_average'])>1e-12):
        raise ValueError('Saved score reconstruction')
    ids, tokens = record['assessment_input_ids'], record['assessment_tokens']
    if (record['selected_positions'] != list(range(len(ids)-3,len(ids))) or
            record['selected_token_ids'] != ids[-3:] or record['selected_tokens'] != tokens[-3:] or
            record['selected_relative_positions'] != [-3,-2,-1] or tokens[-2:] != ['<|end|>','<|assistant|>']):
        raise ValueError('Saved token selection')
    states, logits = tensors['hidden_selected'], tensors['yes_no_logits_selected']
    if states.shape != (layers,1,3,width) or logits.shape != (layers,3,2):
        raise ValueError('Saved hidden/logit tensor dimensions')
    if not torch.isfinite(states).all() or not torch.isfinite(logits).all():
        raise ValueError('Nonfinite saved tensors')
    if not torch.equal(tensors['p_yes_layer_selected'], torch.tensor(p)):
        raise ValueError('JSON/tensor probability mismatch')
    if np.max(np.abs(torch.softmax(logits,dim=-1)[:,:,0].double().numpy()-p)) > .001:
        raise ValueError('Saved-logit CPU softmax replay mismatch')
    if not torch.equal(tensors['raw_yes_minus_no_margins'],logits[:,:,0].float()-logits[:,:,1].float()):
        raise ValueError('Saved raw margin mismatch')
    mean_square = states.float().square().mean(-1)
    if (not torch.equal(tensors['selected_state_mean_square_fp32'],mean_square) or
            not torch.equal(tensors['selected_state_rms_with_epsilon_fp32'],torch.sqrt(mean_square+epsilon))):
        raise ValueError('Saved RMS diagnostics mismatch')


def identity(cfg, data):
    paths = [Path(__file__), HERE/'protocol.json', ROOT/'capstone/kaggle/support.py',
             ROOT/'ql_uncertainty/internal_confidence.py',
             ROOT/'ql_uncertainty/utils.py', ROOT/'ql_uncertainty/prompt.py']
    return {'config': cfg, 'cohort_sha256': sha(data),
            'cohort_manifest_sha256': sha(data.parent/'cohort_manifest.json'),
            'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
            'versions': {name: importlib.metadata.version(name) for name in
                         ['torch', 'transformers', 'numpy', 'accelerate', 'tokenizers', 'huggingface-hub']},
            'python': sys.version}


def execute(args, cfg, rows):
    if not args.execute_gpu:
        raise ValueError('Explicit --execute-gpu required; preflight alone never loads pretrained weights')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or 'T4' not in torch.cuda.get_device_name(0):
        raise ValueError('Expose only GPU 0 on a T4 before starting Python')
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out/'manifest.json'; ident = identity(cfg, args.data)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['identity'] != ident:
            raise ValueError('Source/config/cohort/runtime mismatch; never edit the manifest to force resume')
    else:
        manifest = {'identity': ident, 'git_commit': subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(), 'sessions': []}
        write_json(manifest_path, manifest)
    for row in rows:
        old = valid_saved(args.out/'records'/row['question_id'])
        if old and old['question_sha256'] != row['question_sha256']:
            raise ValueError('Resume question mismatch')
    pending = [r for r in rows if valid_saved(args.out/'records'/r['question_id']) is None]
    if not pending:
        print('Complete checkpoint: no model allocation or inference.'); return
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(ROOT/'.hf-cache'), trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    plans = {r['question_id']: prompts(tokenizer, r['question'], cfg) for r in rows}
    snapshot_sources(ROOT, args.out)
    for item in [Path(__file__), args.data, args.data.parent/'cohort_manifest.json', args.config]:
        target = args.out/'provenance/pilot_source'/item.resolve().relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)
    write_json(args.out/'protocol.json', cfg)
    write_json(args.out/'cohort_manifest.json', json.loads((args.data.parent/'cohort_manifest.json').read_text()))
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(ROOT/'.hf-cache'), torch_dtype=torch.float16, device_map='cuda:0',
        low_cpu_mem_usage=True, attn_implementation=cfg['attention'], trust_remote_code=False).eval()
    if model.config.num_hidden_layers != 32 or next(model.parameters()).dtype != torch.float16:
        raise ValueError('Pinned model architecture/dtype')
    if model.generation_config.eos_token_id != cfg['answer_generation']['eos_token_id']:
        raise ValueError('Pinned model stop-token configuration changed')
    write_json(args.out/'provenance/generation_config.json', model.generation_config.to_dict())
    session = {'gpu': torch.cuda.get_device_name(0), 'model_allocations': 1,
               'loading_seconds': time.perf_counter()-started, 'pending': len(pending)}
    manifest['sessions'].append(session); write_json(manifest_path, manifest)
    snapshot = ROOT/'.hf-cache'/('models--'+cfg['model_name'].replace('/', '--'))/'snapshots'/cfg['model_revision']
    export_readout_context(snapshot, args.out/'provenance/readout_context', cfg['model_revision'])
    archive = args.out.with_suffix('.zip')
    try:
        for offset in range(0, len(pending), cfg['chunk_size']):
            for row in pending[offset:offset+cfg['chunk_size']]:
                plan = plans[row['question_id']]; torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize(); t = time.perf_counter()
                inputs = tokenizer(plan['answer_prompt'], return_tensors='pt', truncation=False).to(model.device)
                with torch.inference_mode():
                    generated = model.generate(**inputs, **cfg['answer_generation'],
                        pad_token_id=tokenizer.pad_token_id)
                continuation = generated[0, inputs.input_ids.shape[1]:].cpu().tolist()
                answer = tokenizer.decode(continuation, skip_special_tokens=True).strip()
                torch.cuda.synchronize(); generation_seconds = time.perf_counter()-t
                del inputs, generated
                t = time.perf_counter(); scores, tensors = score(model, tokenizer, plan['assessment_prompt'])
                torch.cuda.synchronize(); scoring_seconds = time.perf_counter()-t
                stem = args.out/'records'/row['question_id']; stem.parent.mkdir(exist_ok=True)
                temporary = stem.with_suffix('.pt.tmp'); torch.save(tensors, temporary)
                temporary.replace(stem.with_suffix('.pt'))
                record = {**row, **plan, **scores, 'generated_answer': answer,
                    'generated_token_ids': continuation, 'generated_tokens': len(continuation),
                    'hit_length_limit': len(continuation) == cfg['answer_generation']['max_new_tokens'] and continuation[-1] not in cfg['answer_generation']['eos_token_id'],
                    'correct': label_answer(answer, row), 'tensor_sha256': sha(stem.with_suffix('.pt')),
                    'generation_seconds': generation_seconds, 'scoring_seconds': scoring_seconds,
                    'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(), 'status': 'BASELINE_RECORD_PASS'}
                write_json(stem.with_suffix('.json'), record)
                checkpoint_zip(args.out, archive)
                print(row['question_id'], 'saved', flush=True)
        write_json(args.out/'execution_status.json', {'status': 'BASELINE_PILOT_COMPLETE_REVIEW_REQUIRED',
            'records': len(rows), 'extension_variants_executed': [], 'gpu': session['gpu']})
    finally:
        checkpoint_zip(args.out, archive)


def auc(labels, values):
    positive = [v for y, v in zip(labels, values) if y]
    negative = [v for y, v in zip(labels, values) if not y]
    if not positive or not negative:
        return None
    return sum((p > n)+0.5*(p == n) for p in positive for n in negative)/(len(positive)*len(negative))


def metrics(records, cfg):
    import numpy as np
    labels = [r['correct'] for r in records]
    names = ['top_right', 'naive_average', 'ic']
    point = {name: auc(labels, [r[name] for r in records]) for name in names}
    samples = {name: [] for name in names}; deltas = []
    if point['ic'] is not None:
        rng = np.random.default_rng(cfg['bootstrap']['seed'])
        groups = [[i for i, y in enumerate(labels) if y == c] for c in [0, 1]]
        for _ in range(cfg['bootstrap']['replicates']):
            indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]).tolist()
            ys = [labels[i] for i in indices]
            draws = {name: auc(ys, [records[i][name] for i in indices]) for name in names}
            for name in names:
                samples[name].append(draws[name])
            deltas.append(draws['ic']-draws['top_right'])
    interval = lambda x: np.quantile(x, [.025, .975]).tolist() if x else None
    benchmark = None
    if all('generation_seconds' in r for r in records):
        generation_seconds = sum(r['generation_seconds'] for r in records)
        scoring_seconds = sum(r['scoring_seconds'] for r in records)
        benchmark = {'generation_seconds': generation_seconds, 'scoring_seconds': scoring_seconds,
            'generated_tokens': sum(r['generated_tokens'] for r in records),
            'generated_tokens_per_generation_second': sum(r['generated_tokens'] for r in records)/generation_seconds,
            'questions_per_generation_plus_scoring_second': len(records)/(generation_seconds+scoring_seconds),
            'peak_allocated_gib': max(r['peak_cuda_allocated_bytes'] for r in records)/2**30,
            'peak_reserved_gib': max(r['peak_cuda_reserved_bytes'] for r in records)/2**30,
            'length_limit_hits': [r['question_id'] for r in records if r['hit_length_limit']],
            'timing_scope': 'Synchronized generation/scoring; excludes model loading and checkpoint I/O.'}
    return {'status': 'DEBUG_PILOT_ANALYSIS_ONLY', 'n': len(records), 'correct': sum(labels),
        'benchmark': benchmark,
        'accuracy': sum(labels)/len(labels), 'auroc': point,
        'auroc_95_percentile_intervals': {name: interval(v) for name, v in samples.items()},
        'paired_ic_minus_top_right_95_interval': interval(deltas),
        'bootstrap': cfg['bootstrap'], 'single_class_auroc_undefined': point['ic'] is None,
        'limitation': 'Exploratory debugging cohort; intervals condition on observed class counts and are unstable at n=20. No held-out, Table 1, or Extension G claim.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'preflight', 'run', 'analyze'])
    parser.add_argument('--config', type=Path, default=HERE/'protocol.json')
    parser.add_argument('--data', type=Path, default=HERE/'data/debug20.jsonl')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--parquet', type=Path)
    parser.add_argument('--authors', type=Path)
    parser.add_argument('--execute-gpu', action='store_true')
    args = parser.parse_args(); cfg = load_config(args.config)
    if args.action == 'prepare':
        prepare(args, cfg); return
    rows = read_jsonl(args.data)
    cohort_manifest = json.loads((args.data.parent/'cohort_manifest.json').read_text())
    if (len(rows) != cfg['max_queries'] or sha(args.data) != cohort_manifest['cohort_sha256'] or
            cohort_manifest['dataset'] != cfg['dataset'] or
            any(r['partition'] != 'debug_only' for r in rows) or
            len({r['question_sha256'] for r in rows}) != len(rows) or
            len({r['question_id'] for r in rows}) != len(rows) or
            any(not re.fullmatch(r'[A-Za-z0-9_-]+', r['question_id']) for r in rows)):
        raise ValueError('Frozen debugging cohort identity/partition mismatch')
    if args.action == 'preflight':
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
            cache_dir=str(ROOT/'.hf-cache'), local_files_only=True, trust_remote_code=False)
        tokenizer.pad_token = tokenizer.eos_token
        write_json(args.out/'prompt_audit.json', {'status': 'CPU_TOKENIZER_PREFLIGHT_PASS',
            'config': cfg, 'cohort_sha256': sha(args.data), 'model_loaded': False,
            'samples': [{'question_id': r['question_id'], **prompts(tokenizer, r['question'], cfg)} for r in rows]})
    elif args.action == 'run':
        try:
            execute(args, cfg, rows)
        except BaseException as error:
            if args.out.exists():
                write_json(args.out/'execution_status.json', {'status': 'INCOMPLETE', 'error':str(error)})
                checkpoint_zip(args.out, args.out.with_suffix('.zip'))
            raise
    else:
        import torch
        saved_identity = json.loads((args.out/'manifest.json').read_text())['identity']
        expected = identity(cfg, args.data)
        for key in ['config', 'cohort_sha256', 'cohort_manifest_sha256', 'source_sha256']:
            if saved_identity[key] != expected[key]:
                raise ValueError('Analysis source/config/cohort mismatch')
        records = [valid_saved(args.out/'records'/r['question_id']) for r in rows]
        if any(r is None for r in records):
            raise ValueError('Incomplete pilot')
        context = json.loads((args.out/'provenance/readout_context/context.json').read_text())
        if (context['model_revision'] != cfg['model_revision'] or context['yes_no_token_ids'] != cfg['yes_no_ids'] or
                sha(args.out/'provenance/readout_context/weights.safetensors') != context['weights_sha256']):
            raise ValueError('Compact readout context identity/checksum')
        for source, r in zip(rows, records):
            if r['question_sha256'] != source['question_sha256'] or r['correct'] != label_answer(r['generated_answer'], source):
                raise ValueError('Question or frozen-label mismatch')
            tensors = torch.load(args.out/'records'/(r['question_id']+'.pt'),map_location='cpu',weights_only=True)
            if tensors['hidden_selected'].dtype != torch.float16 or tensors['yes_no_logits_selected'].dtype != torch.float16:
                raise ValueError('Pretrained tensor precision')
            validate_record(r,tensors,context['rms_norm_eps'])
        write_json(args.out/'analysis.json', metrics(records, cfg))
        checkpoint_zip(args.out, args.out.with_suffix('.zip'))


if __name__ == '__main__':
    main()
