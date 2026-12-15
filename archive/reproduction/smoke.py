"""Bounded, instrumented execution of the unmodified authors' public IC API."""
import argparse
import hashlib
import importlib.metadata
import json
import os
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
from ql_uncertainty.utils import create_prompt, last_index


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=10, choices=range(10, 21))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tiny-validation', action='store_true',
                        help='Random tiny Phi3 on CPU; validates plumbing only, never paper results.')
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'capstone/config.json').read_text())
    source = ROOT / 'capstone/data/gsm8k_phi3_first20.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines()][:args.n]
    assert len(rows) == args.n
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'transformers', 'accelerate', 'numpy', 'tokenizers', 'huggingface-hub')}
    identity = {'config': cfg, 'n': args.n, 'tiny_validation': args.tiny_validation,
                'input_sha256': sha(source), 'runner_sha256': sha(__file__),
                'authors_source_sha256': {str(p.relative_to(ROOT)): sha(p)
                                          for p in sorted((ROOT / 'ql_uncertainty').glob('*.py'))},
                'versions': versions}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())['identity'] != identity:
            raise RuntimeError('Output directory belongs to a different configuration. Choose a new --out.')
    else:
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        atomic_json(manifest, {'identity': identity, 'git_commit': commit,
                              'python': sys.version, 'created_unix': time.time()})
    pending = []
    for row in rows:
        stem = out / f"sample_{row['source_index']:03d}"
        record = stem.with_suffix('.json')
        tensor = stem.with_suffix('.pt')
        if record.exists() and tensor.exists():
            saved = json.loads(record.read_text())
            if saved['tensor_sha256'] == sha(tensor) and saved['query'] == row['query']:
                continue
        pending.append(row)
    if pending:
        if not args.tiny_validation and not torch.cuda.is_available():
            raise RuntimeError('Select a GPU runtime in Colab. The paper model is not loaded on CPU.')
        cache = str(ROOT / '.hf-cache')
        tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
                                                 cache_dir=cache, trust_remote_code=False)
        tokenizer.pad_token = tokenizer.eos_token
        targets = [tokenizer.encode(word, add_special_tokens=False) for word in ('Yes', 'No')]
        if any(len(ids) != 1 for ids in targets):
            raise RuntimeError(f'Authors implementation requires one token per answer: {targets}')
        torch.manual_seed(0)
        if args.tiny_validation:
            model_config = AutoConfig.from_pretrained(cfg['model_name'], revision=cfg['model_revision'],
                                                      cache_dir=cache, trust_remote_code=False)
            model_config.hidden_size = 32
            model_config.intermediate_size = 64
            model_config.num_hidden_layers = 2
            model_config.num_attention_heads = 4
            model_config.num_key_value_heads = 4
            model_config._attn_implementation = 'eager'
            model = AutoModelForCausalLM.from_config(model_config)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg['model_name'], revision=cfg['model_revision'], cache_dir=cache,
                torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cuda:0',
                attn_implementation=cfg['attn_implementation'], trust_remote_code=False)
        model.eval()
        estimator = QLUncertainty(model, tokenizer, method='internal_confidence', target_tokens=targets)
        for row in pending:
            started = time.time()
            prompt = tokenizer.apply_chat_template(create_prompt(row['query'], cfg['examples']),
                                                   tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, padding=True, return_tensors='pt', truncation=True)
            # Check the actual authors' tokenization did not silently truncate this sample.
            raw_ids = tokenizer(prompt, truncation=False)['input_ids']
            if encoded.input_ids[0].tolist() != raw_ids:
                raise RuntimeError('Truncation would invalidate this smoke-test query.')
            tokens = tokenizer.convert_ids_to_tokens(encoded.input_ids[0])
            start = last_index(tokens, 'Question') + 2
            query_tokens = tokens[start:]
            k = min(cfg['last_k_token'], len(query_tokens))
            if k == 0:
                raise RuntimeError('Authors token-boundary search returned an empty slice.')
            hidden, logits, probabilities = [], [], []

            def observe_head(module, inputs, output):
                # Passive observation: returns None and leaves every original tensor untouched.
                selected = output.squeeze(0)[:, torch.tensor(targets, dtype=torch.long)].squeeze(-1)
                hidden.append(inputs[0][:, -k:, :].detach().cpu().clone())
                logits.append(selected.detach().cpu().clone())
                probabilities.append(torch.softmax(selected, dim=-1)[:, 0].tolist())

            handle = model.lm_head.register_forward_hook(observe_head)
            if torch.cuda.is_available() and not args.tiny_validation:
                torch.cuda.reset_peak_memory_stats()
            try:
                score = float(estimator.estimate(row['query'], cfg['last_k_token'], cfg['examples']))
            finally:
                handle.remove()
            matrix = np.array(probabilities, dtype=float).T
            assert matrix.shape == (len(query_tokens), model.config.num_hidden_layers + 1)
            chosen = matrix[-k:]
            # Independent recomputation checks orientation, token selection, and aggregation.
            layer_weights = np.exp(-cfg['locality_w'] * np.arange(chosen.shape[1]-1, -1, -1)**2)
            layer_weights /= layer_weights.sum()
            token_weights = np.exp(-cfg['locality_w'] * np.arange(k-1, -1, -1)**2)
            token_weights /= token_weights.sum()
            reconstructed = float(np.sum(chosen * layer_weights * token_weights[:, None]))
            assert abs(score - reconstructed) < 1e-12, (score, reconstructed)
            assert np.isfinite(matrix).all() and 0 <= score <= 1
            stem = out / f"sample_{row['source_index']:03d}"
            tensor = stem.with_suffix('.pt')
            temp = tensor.with_suffix('.pt.tmp')
            torch.save({'input_ids': encoded.input_ids, 'attention_mask': encoded.attention_mask,
                        'hidden_last_k': torch.stack(hidden),
                        'yes_no_logits': torch.stack(logits), 'p_yes': torch.tensor(matrix)}, temp)
            with temp.open('rb') as stream:
                os.fsync(stream.fileno())
            os.replace(temp, tensor)
            record = {'source_index': row['source_index'], 'query': row['query'],
                      'reference_answer': row['answer'], 'authors_label': row['label'],
                      'label_note': 'Existing authors label; no new answer generation or correctness evaluation.',
                      'prompt': prompt, 'input_tokens': tokens, 'input_ids': encoded.input_ids[0].tolist(),
                      'start_index_plus_two': start, 'query_tokens': query_tokens,
                      'target_tokens_yes_no': targets, 'query_probs': matrix.tolist(),
                      'last_k_token': k, 'layer_weights': layer_weights.tolist(),
                      'token_weights': token_weights.tolist(), 'p_yes_final': float(matrix[-1, -1]),
                      'naive_mean': float(chosen.mean()), 'internal_confidence': score,
                      'reconstructed_ic': reconstructed, 'seconds': time.time()-started,
                      'tensor_sha256': sha(tensor), 'tiny_validation': args.tiny_validation,
                      'gpu': torch.cuda.get_device_name() if not args.tiny_validation else None,
                      'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if not args.tiny_validation else 0,
                      'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved() if not args.tiny_validation else 0}
            atomic_json(stem.with_suffix('.json'), record)
            print(f"{row['source_index']:03d}: IC={score:.6f}; persisted to {out}", flush=True)
    records = [json.loads((out / f"sample_{row['source_index']:03d}.json").read_text()) for row in rows]
    atomic_json(out / 'summary.json', {'completed': len(records), 'tiny_validation': args.tiny_validation,
                                     'scores': [{'source_index': r['source_index'],
                                                 'internal_confidence': r['internal_confidence']} for r in records]})
    print(f'Complete: {len(records)} samples. Rerunning the same command resumes safely.')


if __name__ == '__main__':
    main()
