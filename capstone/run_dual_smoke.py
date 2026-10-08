"""Same ten questions, both named modes, one shared model allocation. No method edits."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from ql_uncertainty import QLUncertainty
from ql_uncertainty.internal_confidence import InternalConfidence, compute_positional_attention
from modes import CURRENT, REFERENCE, MODES, load_inputs, plan
from contracts import compare, question_hash, require, validate
from smoke import atomic_json, sha


def saved_record(out, row, mode):
    stem = out/mode/f"sample_{row['source_index']:03d}"
    if not stem.with_suffix('.json').exists() or not stem.with_suffix('.pt').exists():
        return None
    record = json.loads(stem.with_suffix('.json').read_text())
    if record['tensor_sha256'] != sha(stem.with_suffix('.pt')):
        return None
    validate(record)
    require(record['raw_question'] == row['query'] and record['source_index'] == row['source_index'],
            'Resume query identity')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tiny-validation', action='store_true', help='Offline random tiny CPU model only.')
    args = parser.parse_args()
    cfg = json.loads((ROOT/'capstone/config.json').read_text())
    require(cfg['last_k_token'] == 3 and cfg['locality_w'] == 1.0 and cfg['examples'] == [], 'Fixed smoke settings')
    rows, refs = load_inputs()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        (out/mode).mkdir(exist_ok=True)
    identity = {'phase': '1.5', 'n': 10, 'modes': list(MODES), 'tiny_validation': args.tiny_validation,
                'config': cfg, 'source_sha256': sha(ROOT/'capstone/data/gsm8k_phi3_first20.jsonl'),
                'reference_sha256': sha(ROOT/'capstone/data/authors_gsm8k_phi3_first20.jsonl'),
                'code_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                               [Path(__file__), ROOT/'capstone/modes.py', ROOT/'capstone/contracts.py', ROOT/'capstone/smoke.py']},
                'authors_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT/'ql_uncertainty').glob('*.py'))},
                'versions': {name: importlib.metadata.version(name) for name in
                             ['torch', 'transformers', 'numpy', 'accelerate', 'tokenizers', 'huggingface-hub']}}
    manifest_path = out/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        require(manifest['identity'] == identity, 'Configuration/source/version mismatch; use a new output directory.')
    else:
        manifest = {'identity': identity, 'git_commit': subprocess.check_output(
                    ['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip(),
                    'created_unix': time.time(), 'python': sys.version}
        atomic_json(manifest_path, manifest)
    pending = [(row, ref, mode) for row, ref in zip(rows, refs) for mode in MODES
               if saved_record(out, row, mode) is None]
    if pending:
        if not args.tiny_validation:
            require(torch.cuda.is_available(), 'Choose a Colab GPU runtime; pretrained CPU inference is disabled.')
        cache = str(ROOT/'.hf-cache')
        tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
                                                 cache_dir=cache, trust_remote_code=False,
                                                 local_files_only=args.tiny_validation)
        tokenizer.pad_token = tokenizer.eos_token
        # All token-position plans are checked BEFORE any model is allocated.
        plans = {(r['source_index'], m): plan(tokenizer, r['query'], m, ref['query_tokens'])
                 for r, ref in zip(rows, refs) for m in MODES}
        load_start = time.time()
        torch.manual_seed(0)
        if args.tiny_validation:
            model_config = AutoConfig.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
                                                      cache_dir=cache, local_files_only=True, trust_remote_code=False)
            model_config.hidden_size = 32
            model_config.intermediate_size = 64
            model_config.num_hidden_layers = 2
            model_config.num_attention_heads = 4
            model_config.num_key_value_heads = 4
            model_config._attn_implementation = 'eager'
            model = AutoModelForCausalLM.from_config(model_config)
        else:
            # The only pretrained model loading call, outside both sample and mode loops.
            model = AutoModelForCausalLM.from_pretrained(
                cfg['model_name'], revision=cfg['model_revision'], cache_dir=cache,
                torch_dtype=torch.float16, device_map='cuda:0', low_cpu_mem_usage=True,
                attn_implementation='eager', trust_remote_code=False)
        model.eval()
        require(model.config.num_hidden_layers == (2 if args.tiny_validation else 32), 'Model block count')
        manifest.setdefault('sessions', []).append({'model_allocations': 1,
                                                   'model_loading_seconds': time.time()-load_start,
                                                   'pending_mode_runs': len(pending),
                                                   'gpu': None if args.tiny_validation else torch.cuda.get_device_name(0)})
        atomic_json(manifest_path, manifest)
        for row, ref, mode in pending:
            started = time.time()
            metadata = plans[(row['source_index'], mode)]
            k = len(metadata['selected_positions'])
            targets = metadata['yes_no_ids']
            hidden, logits, p_yes = [], [], []

            def observe_head(module, inputs, output):
                selected = output.squeeze(0)[:, torch.tensor(targets, dtype=torch.long)].squeeze(-1)
                hidden.append(inputs[0][:,-k:,:].detach().cpu().clone())
                logits.append(selected.detach().cpu().clone())
                p_yes.append(torch.softmax(selected, dim=-1)[:,0].tolist())

            handle = model.lm_head.register_forward_hook(observe_head)
            if not args.tiny_validation:
                torch.cuda.reset_peak_memory_stats()
            try:
                if mode == CURRENT:
                    implementation_ic = float(QLUncertainty(model, tokenizer, method='internal_confidence',
                                              target_tokens=targets).estimate(row['query'], 3, []))
                else:
                    # Same unmodified calculator and aggregator; only the wrapper's prompt differs.
                    implementation_ic = float(InternalConfidence(model, tokenizer, target_tokens=targets)
                                              .estimate(metadata['prompt'], 3))
            finally:
                handle.remove()
            full = np.array(p_yes, dtype=float)  # hidden-state entries x retained tokens
            require(full.shape == (model.config.num_hidden_layers+1, metadata['retained_token_count']),
                    'Forward/head matrix dimensions')
            selected = full[:,-k:]
            lw = compute_positional_attention(full.shape[0], full.shape[0]-1, w=1.0)
            tw = compute_positional_attention(k, k-1, w=1.0)
            reconstructed = float(np.sum(selected*lw[:,None]*tw[None,:]))
            record = {**metadata, 'source_index': row['source_index'], 'raw_question': row['query'],
                      'question_sha256': question_hash(row['query']), 'reference_answer': row['answer'],
                      'authors_label': row['label'], 'tiny_validation': args.tiny_validation,
                      'num_hidden_layers': model.config.num_hidden_layers,
                      'layer_indices': list(range(full.shape[0])), 'locality_w': 1.0,
                      'layer_weights': lw.tolist(), 'token_weights': tw.tolist(),
                      'p_yes_layer_retained': full.tolist(), 'p_yes_layer_selected': selected.tolist(),
                      'top_right_p_yes': float(selected[-1,-1]),
                      'naive_average_p_yes': float(selected.mean()), 'ic': implementation_ic,
                      'reconstructed_ic': reconstructed, 'seconds': time.time()-started,
                      'peak_cuda_allocated_bytes': 0 if args.tiny_validation else torch.cuda.max_memory_allocated(),
                      'peak_cuda_reserved_bytes': 0 if args.tiny_validation else torch.cuda.max_memory_reserved(),
                      'sanity_checks': 'PASS'}
            validate(record)
            stem = out/mode/f"sample_{row['source_index']:03d}"
            tensor = stem.with_suffix('.pt')
            temp = tensor.with_suffix('.pt.tmp')
            torch.save({'input_ids': torch.tensor(metadata['input_ids']), 'hidden_selected': torch.stack(hidden),
                        'yes_no_logits_layer_retained': torch.stack(logits),
                        'p_yes_layer_selected': torch.tensor(selected)}, temp)
            temp.replace(tensor)
            record['tensor_sha256'] = sha(tensor)
            atomic_json(stem.with_suffix('.json'), record)
            print(f"{row['source_index']:03d} {mode}: IC={implementation_ic:.6f}; saved", flush=True)
    pairs = []
    for row in rows:
        pair = compare(*(saved_record(out, row, m) for m in MODES))
        atomic_json(out/f"sample_{row['source_index']:03d}_comparison.json", pair)
        pairs.append(pair)
    atomic_json(out/'summary.json', {'completed_pairs': 10, 'completed_mode_runs': 20,
                'sanity_checks': 'PASS', 'tiny_validation': args.tiny_validation,
                'gpu_smoke_pass': not args.tiny_validation,
                'difference_sign': 'REFERENCE minus CURRENT',
                'mean_delta_ic': float(np.mean([p['delta_ic'] for p in pairs]))})
    print('PASS: twenty mode runs paired and validated.'+
          (' CPU pipeline only; not a pretrained GPU result.' if args.tiny_validation else ''))


if __name__ == '__main__':
    main()
