"""Approved D1/D2 debugging protocol v2.0; no Extension G or research reservation."""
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
from capstone.triviaqa import workflow as legacy
from capstone.triviaqa_v2.evaluation import evaluate_answer, evaluator_identity

read_jsonl = legacy.read_jsonl

canonical_question = legacy.canonical_question

question_key = legacy.question_key

normalize_answer = legacy.normalize_answer

def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if (cfg['role'] != 'debug_only' or not cfg['max_queries'] == 32 or
            cfg['last_k_token'] != 3 or cfg['locality_w'] != 1.0 or
            cfg['dtype'] != 'float16' or cfg['attention'] != 'eager' or
            cfg['yes_no_ids'] != [3869, 1939] or
            not 1 <= cfg['chunk_size'] <= cfg['max_queries'] or
            len(cfg['assessment_examples']) != 2 or len(cfg['answer_examples']) != 2 or
            cfg['assessment_policy'] != 'REFERENCE_POSITION_RECONSTRUCTION_WITH_TWO_EXAMPLES' or
            cfg['label_policy'] != 'canonical_rougeL_f1_gt_0_3_RECONSTRUCTED' or
            cfg.get('protocol_version') != '2.0'):
        raise ValueError('This workflow is restricted to the declared baseline debugging pilot')
    if cfg['answer_generation'] != {'do_sample': False, 'num_beams': 1,
                                    'max_new_tokens': 128, 'use_cache': True,
                                    'eos_token_id': [32000, 32001, 32007]}:
        raise ValueError('Greedy answer protocol changed')
    if (cfg['bootstrap']['confidence'] != 0.95 or cfg['bootstrap']['replicates'] != 2000 or
            cfg['bootstrap']['method'] != 'paired_class_stratified_query_percentile'):
        raise ValueError('Declared bootstrap protocol changed')
    approved=json.loads((ROOT/'capstone/phase21/proposal_v0.1.json').read_text())
    old=json.loads((ROOT/'capstone/triviaqa/protocol.json').read_text())
    for key in ['model_name','model_revision','dtype','attention','assessment_examples','answer_examples']:
        if cfg[key]!=old[key]: raise ValueError('Approved prompt/model configuration changed')
    dataset=dict(old['dataset'],selection_seed='MATH4995-debug32-v2-2026-10-24')
    if cfg['dataset']!=dataset or cfg['bootstrap']['seed']!=4995:
        raise ValueError('Pinned validation source/debug selection or bootstrap seed changed')
    if cfg['numerical_checks']!={'ic_atol':1e-12,'saved_logit_fp16_cpu_probability_atol':.001,
            'rms_reference_rtol':1e-6,'rms_reference_atol':1e-7}:
        raise ValueError('Approved numerical tolerances changed')
    if evaluator_identity()['source_sha256']!=approved['evaluation']['installed_package_source_sha256'] or evaluator_identity()['rouge_score_version']!='0.1.2':
        raise ValueError('Pinned reconstructed evaluator source changed')
    return cfg

prompts = legacy.prompts

score = legacy.score

valid_saved = legacy.valid_saved

def label_answer(answer, row):
    return evaluate_answer(answer, row)['primary_rouge_correct']

def validate_record(record, tensors, epsilon, layers=33, width=3072):
    """Check original diagnostics portably; never change saved scientific data."""
    import torch
    states = tensors['hidden_selected']
    ms64 = states.double().square().mean(-1)
    rms64 = (ms64+epsilon).sqrt()
    for key, reference in [('selected_state_mean_square_fp32', ms64),
                           ('selected_state_rms_with_epsilon_fp32', rms64)]:
        if not torch.isfinite(tensors[key]).all() or not torch.allclose(
                tensors[key].double(), reference, rtol=1e-6, atol=1e-7):
            raise ValueError('Stored RMS diagnostics fail independent FP64 reference')
    ms32 = states.float().square().mean(-1)
    local = dict(tensors, selected_state_mean_square_fp32=ms32,
                 selected_state_rms_with_epsilon_fp32=(ms32+epsilon).sqrt())
    legacy.validate_record(record, local, epsilon, layers=layers, width=width)

def validate_complete_record(row, record, tensors, cfg, plan=None):
    import torch
    if any(record.get(k) != v for k,v in row.items()):
        raise ValueError('Saved source row/aliases/debug-role mismatch')
    if plan and any(record.get(k) != v for k,v in plan.items()):
        raise ValueError('Saved rendered prompt/tokenization mismatch')
    evaluation = evaluate_answer(record['generated_answer'], row)
    if record.get('evaluation') != evaluation or record['correct'] != evaluation['primary_rouge_correct']:
        raise ValueError('Primary or supplementary evaluator mismatch')
    ids = record['generated_token_ids']
    stop = bool(ids) and ids[-1] in cfg['answer_generation']['eos_token_id']
    capped = len(ids) == 128 and not stop
    if (not 1 <= len(ids) <= 128 or record['generated_tokens'] != len(ids) or
            record['hit_length_limit'] != capped or
            record['stop_reason'] != ('eos' if stop else 'max_new_tokens') or
            (not stop and not capped)):
        raise ValueError('Full-continuation stop/length contract')
    if any(tensors[k].dtype != torch.float16 for k in ['hidden_selected','yes_no_logits_selected']):
        raise ValueError('Pretrained tensor precision')
    validate_record(record, tensors, 1e-5)

def snapshot_v2_sources(base):
    path = base/'provenance/source_manifest.json'
    meta = json.loads(path.read_text())
    paths = list(HERE.glob('*.py'))+[HERE/'protocol.json', HERE/'requirements.txt',
            ROOT/'capstone/triviaqa/workflow.py',ROOT/'capstone/phase21/proposal_v0.1.json']+list((HERE/'data').glob('*'))
    paths += [p for p in (ROOT/'capstone/phase22').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    for source in paths:
        if not source.is_file():
            continue
        rel = source.relative_to(ROOT)
        target = base/'provenance/source'/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source,target)
        meta['files_sha256'][str(rel)] = sha(source)
    meta['role'] = 'Approved D1/D2 Phi-TriviaQA debug32; no research cohort or Extension G'
    write_json(path,meta)

def wilson(correct, count):
    z=1.959963984540054; p=correct/count
    center=(p+z*z/(2*count))/(1+z*z/count)
    radius=z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/(1+z*z/count)
    return [center-radius, center+radius]

def metrics(records, cfg):
    import numpy as np
    primary = legacy.metrics(records, cfg)
    primary['limitation'] = ('Exploratory debug32; intervals condition on observed correctness class counts. '
                             'No Table 1, held-out, semantic-truth or Extension G claim.')
    primary['accuracy_95_wilson_interval'] = wilson(primary['correct'],len(records))
    evaluators = {}
    for title,key in [('primary_canonical_rouge','primary_rouge_correct'),
                      ('strict_alias_em','strict_alias_em_correct'),
                      ('maximum_alias_rouge','max_alias_rouge_correct')]:
        alternate=[dict(r,correct=r['evaluation'][key]) for r in records]
        result=legacy.metrics(alternate,cfg)
        result['accuracy_95_wilson_interval']=wilson(result['correct'],len(records))
        result['limitation']=primary['limitation']
        evaluators[title]=result
    lengths=[r['generated_tokens'] for r in records]
    primary['evaluators']=evaluators
    primary['token_f1_continuous']={'mean':float(np.mean([r['evaluation']['max_alias_token_f1'] for r in records])),
        'interpretation':'Continuous supplementary overlap; no binary accuracy or AUROC target is defined.'}
    primary['generation_lengths']={'minimum':min(lengths),'median':float(np.median(lengths)),
        'mean':float(np.mean(lengths)),'maximum':max(lengths),'cap_count':sum(r['hit_length_limit'] for r in records),
        'token_count_includes_stop_if_present':True}
    primary['disagreement_ids']={key:[r['question_id'] for r in records if r['correct']!=r['evaluation'][key]]
        for key in ['strict_alias_em_correct','max_alias_rouge_correct']}
    primary['evaluator_identity']=evaluator_identity()
    return primary

def pending_rows(rows, out, cfg, plans=None):
    import torch
    pending=[]
    for row in rows:
        stem=out/'records'/row['question_id']
        record=valid_saved(stem)
        if record is None:
            pending.append(row)
        else:
            tensors=torch.load(stem.with_suffix('.pt'),map_location='cpu',weights_only=True)
            validate_complete_record(row,record,tensors,cfg,(plans or {}).get(row['question_id']))
    return pending

def identity(cfg, data):
    paths = [Path(__file__), HERE/'evaluation.py', HERE/'protocol.json',
             ROOT/'capstone/phase21/proposal_v0.1.json',
             ROOT/'capstone/triviaqa/workflow.py', ROOT/'capstone/kaggle/support.py',
             ROOT/'ql_uncertainty/internal_confidence.py',
             ROOT/'ql_uncertainty/utils.py', ROOT/'ql_uncertainty/prompt.py']
    return {'config': cfg, 'cohort_sha256': sha(data),
            'cohort_manifest_sha256': sha(data.parent/'cohort_manifest.json'),
            'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
            'versions': {name: importlib.metadata.version(name) for name in
                         ['torch', 'transformers', 'numpy', 'accelerate', 'tokenizers', 'huggingface-hub', 'rouge-score', 'nltk']},
            'python': sys.version, 'evaluator_identity': evaluator_identity()}

def execute(args, cfg, rows):
    if not args.execute_gpu:
        raise ValueError('Explicit --execute-gpu required; preflight alone never loads pretrained weights')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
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
    pending = pending_rows(rows, args.out, cfg)
    if not pending:
        print('Complete checkpoint: no model allocation or inference.'); return
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(ROOT/'.hf-cache'), trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    plans = {r['question_id']: prompts(tokenizer, r['question'], cfg) for r in rows}
    snapshot_sources(ROOT, args.out)
    snapshot_v2_sources(args.out)
    for item in [Path(__file__), args.data, args.data.parent/'cohort_manifest.json', args.config]:
        target = args.out/'provenance/pilot_source'/item.resolve().relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)
    write_json(args.out/'protocol.json', cfg)
    write_json(args.out/'cohort_manifest.json', json.loads((args.data.parent/'cohort_manifest.json').read_text()))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or 'T4' not in torch.cuda.get_device_name(0):
        raise ValueError('Expose only GPU 0 on a T4 before starting Python')
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
        cache_dir=str(ROOT/'.hf-cache'), torch_dtype=torch.float16, device_map='cuda:0',
        low_cpu_mem_usage=True, attn_implementation=cfg['attention'], trust_remote_code=False).eval()
    if (model.config.num_hidden_layers != 32 or model.config.hidden_size != 3072 or
            model.config.rms_norm_eps != 1e-5 or model.lm_head.bias is not None or
            next(model.parameters()).dtype != torch.float16 or model.lm_head.weight.dtype != torch.float16):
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
                if not 1 <= len(continuation) <= 128 or (len(continuation)<128 and continuation[-1] not in cfg['answer_generation']['eos_token_id']):
                    raise ValueError('Unexpected generation stop; preserve outputs, do not adapt policy')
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
                    'evaluation': evaluate_answer(answer, row),
                    'correct': label_answer(answer, row), 'tensor_sha256': sha(stem.with_suffix('.pt')),
                    'generation_seconds': generation_seconds, 'scoring_seconds': scoring_seconds,
                    'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(), 'status': 'D1_D2_DEBUG32_RECORD_PASS',
                    'stop_reason': 'eos' if continuation and continuation[-1] in cfg['answer_generation']['eos_token_id'] else 'max_new_tokens'}
                validate_complete_record(row,record,tensors,cfg,plan)
                write_json(stem.with_suffix('.json'), record)
                checkpoint_zip(args.out, archive)
                print(row['question_id'], 'saved', flush=True)
        write_json(args.out/'execution_status.json', {'status': 'BASELINE_PILOT_COMPLETE_REVIEW_REQUIRED',
            'records': len(rows), 'extension_variants_executed': [], 'gpu': session['gpu']})
    finally:
        checkpoint_zip(args.out, archive)

auc = legacy.auc

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight', 'run', 'analyze'])
    parser.add_argument('--config', type=Path, default=HERE/'protocol.json')
    parser.add_argument('--data', type=Path, default=HERE/'data/debug32.jsonl')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--parquet', type=Path)
    parser.add_argument('--authors', type=Path)
    parser.add_argument('--execute-gpu', action='store_true')
    args = parser.parse_args(); cfg = load_config(args.config)
    rows = read_jsonl(args.data)
    cohort_manifest = json.loads((args.data.parent/'cohort_manifest.json').read_text())
    if (len(rows) != cfg['max_queries'] or sha(args.data) != cohort_manifest['cohort_sha256'] or
            cohort_manifest['dataset'] != cfg['dataset'] or
            any(r['partition'] != 'debug_only' for r in rows) or
            len({r['question_sha256'] for r in rows}) != len(rows) or
            len({r['question_id'] for r in rows}) != len(rows) or
            any(r['question_sha256']!=question_key(r['question']) for r in rows) or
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
            if r.get('evaluation') != evaluate_answer(r['generated_answer'], source):
                raise ValueError('Saved supplementary evaluator mismatch')
            tensors = torch.load(args.out/'records'/(r['question_id']+'.pt'),map_location='cpu',weights_only=True)
            if tensors['hidden_selected'].dtype != torch.float16 or tensors['yes_no_logits_selected'].dtype != torch.float16:
                raise ValueError('Pretrained tensor precision')
            validate_complete_record(source,r,tensors,cfg)
        write_json(args.out/'analysis.json', metrics(records, cfg))
        checkpoint_zip(args.out, args.out.with_suffix('.zip'))

if __name__ == '__main__':
    main()
