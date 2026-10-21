"""Kaggle storage/provenance helpers. No readout variants or inference methods."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    os.replace(temp, path)


def is_run(path):
    try:
        identity = json.loads((path/'manifest.json').read_text())['identity']
        return identity['phase'] == '1.5' and identity['n'] == 10
    except (OSError, ValueError, KeyError):
        return False


def restore_checkpoint(base, input_root, resume_from=''):
    """Copy an immutable attached run into writable storage; never merge two runs."""
    base, input_root = Path(base), Path(input_root)
    destination = base/'run'
    if (destination/'manifest.json').exists():
        if not is_run(destination):
            raise ValueError('Existing output is not a dual-mode 10-question run.')
        return {'source': str(destination), 'action': 'continue existing writable run'}
    source = Path(resume_from) if resume_from else None
    if source is None:
        candidates = sorted(p.parent for p in input_root.rglob('manifest.json') if is_run(p.parent))
        if len(candidates) > 1:
            raise ValueError('Multiple attached checkpoints. Set RESUME_FROM to the intended run folder.')
        source = candidates[0] if candidates else None
    if source is None:
        return {'source': None, 'action': 'fresh run; no attached checkpoint found'}
    if not is_run(source):
        raise ValueError('RESUME_FROM must name the folder containing a dual-mode manifest.json.')
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Refusing to merge checkpoint into a nonempty run folder.')
    shutil.copytree(source, destination, dirs_exist_ok=True)
    # Preserve compact readout context if the previous session had exported it.
    old_context = source.parent/'provenance'/'readout_context'
    if old_context.is_dir():
        shutil.copytree(old_context, base/'provenance'/'readout_context', dirs_exist_ok=True)
    result = {'source': str(source), 'action': 'copied attached immutable checkpoint',
              'source_manifest_sha256': sha(source/'manifest.json')}
    write_json(base/'provenance'/'restore.json', result)
    return result


def snapshot_sources(repo, base):
    repo, base = Path(repo), Path(base)
    provenance = base/'provenance'
    provenance.mkdir(parents=True, exist_ok=True)
    paths = [p for folder in ['ql_uncertainty', 'capstone/data', 'capstone/research']
             for p in (repo/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths += list((repo/'capstone').glob('*.py')) + list((repo/'capstone/kaggle').glob('*.py'))
    paths += [repo/'capstone/config.json', repo/'capstone/requirements-smoke.txt', repo/'LICENSE']
    for p in paths:
        target = provenance/'source'/p.relative_to(repo)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    revision = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'], text=True).strip()
    state = subprocess.check_output(['git','-C',str(repo),'status','--porcelain'], text=True)
    write_json(provenance/'source_manifest.json', {
        'checkout_commit': revision, 'working_tree_status': state,
        'files_sha256': {str(p.relative_to(repo)): sha(p) for p in paths},
        'role': 'GSM8K execution diagnostic; not the Phi-TriviaQA reproduction or Extension G',
        'research_plan': '2026-10-14_RESEARCH_DIRECTIONS_EXPANDED.md',
        'readout_semantics': 'Embedding plus intermediate residual states, final entry already final-RMSNorm normalized.',
        'extension_variants_executed': []})
    packages = sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()
                      if d.metadata.get('Name'))
    write_json(provenance/'runtime.json', {'python': sys.version,
               'packages': [{'name': name, 'version': version} for name, version in packages],
               'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'kaggle_run_type': os.environ.get('KAGGLE_KERNEL_RUN_TYPE')})
    phi_source = Path(importlib.metadata.distribution('transformers').locate_file(
        'transformers/models/phi3/modeling_phi3.py'))
    if phi_source.is_file():
        target = provenance/'library_source'/'modeling_phi3.py'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(phi_source, target)
        write_json(provenance/'library_source'/'source.json', {
            'package':'transformers', 'version':importlib.metadata.version('transformers'),
            'path_in_package':'transformers/models/phi3/modeling_phi3.py',
            'sha256':sha(phi_source), 'note':'Original source header/license retained.'})


def export_readout_context(snapshot, destination, model_revision, target_ids=(3869,1939)):
    """CPU-only extraction of original weights/config for later authorized work.

    No hidden-state normalization, margins, temperatures or scientific variants
    are computed here. Original stored tensors and FP16 loading casts are retained.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch
    snapshot, destination = Path(snapshot), Path(destination)
    meta_path = destination/'context.json'
    tensor_path = destination/'weights.safetensors'
    if meta_path.exists() and tensor_path.exists():
        old = json.loads(meta_path.read_text())
        if old['model_revision'] != model_revision or old['weights_sha256'] != sha(tensor_path):
            raise ValueError('Existing readout context has different/corrupt weights.')
        return old
    config = json.loads((snapshot/'config.json').read_text())
    index_path = snapshot/'model.safetensors.index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())['weight_map']
    else:
        with safe_open(snapshot/'model.safetensors', framework='pt', device='cpu') as handle:
            index = {key: 'model.safetensors' for key in handle.keys()}
    names = ['model.norm.weight', 'lm_head.weight']
    if any(name not in index for name in names) or 'lm_head.bias' in index:
        raise ValueError('Pinned model tensor naming or bias-free head assumption changed.')
    tensors, shards = {}, {}
    for name in names:
        shard = snapshot/index[name]
        with safe_open(shard, framework='pt', device='cpu') as handle:
            if name == 'lm_head.weight':
                view = handle.get_slice(name)
                value = torch.stack([view[i:i+1,:].squeeze(0) for i in target_ids])
                key = 'yes_no_head_rows'
            else:
                value = handle.get_tensor(name)
                key = 'final_rmsnorm_weight'
        tensors[key+'_stored'] = value.contiguous()
        tensors[key+'_fp16'] = value.to(torch.float16).contiguous()
        shards[name] = index[name]
    if tensors['yes_no_head_rows_fp16'].shape != (2, config['hidden_size']):
        raise ValueError('Output-head dimensions differ from model config.')
    destination.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(tensor_path.with_suffix('.tmp')))
    tensor_path.with_suffix('.tmp').replace(tensor_path)
    for name in ['config.json','tokenizer_config.json','special_tokens_map.json','generation_config.json']:
        if (snapshot/name).is_file():
            shutil.copyfile(snapshot/name, destination/name)
    metadata = {'model_revision': model_revision, 'yes_no_token_ids': list(target_ids),
                'hidden_size': config['hidden_size'], 'num_hidden_layers': config['num_hidden_layers'],
                'rms_norm_eps': config['rms_norm_eps'], 'head_has_bias': False,
                'tensors': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k,v in tensors.items()},
                'weights_sha256': sha(tensor_path), 'source_shards': shards,
                'config_sha256': sha(snapshot/'config.json'),
                'scientific_readout_computed': False,
                'note': 'Weights copied from pinned cache on CPU; FP16 casts match requested model-loading dtype. No R1/R2/R3 or RMS statistics evaluated.'}
    write_json(meta_path, metadata)
    return metadata


def checkpoint_zip(base, archive):
    """Archive only the explicit artifact folder, never credentials or model cache."""
    base, archive = Path(base), Path(archive)
    temporary = archive.with_suffix('.tmp')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(base.rglob('*')):
            if p.is_file() and not p.is_symlink() and not p.name.endswith('.tmp'):
                if any(x in {'.git','.venv','.hf-cache','__pycache__'} for x in p.relative_to(base).parts):
                    continue
                bundle.write(p, Path(base.name)/p.relative_to(base))
    os.replace(temporary, archive)
    return {'archive': str(archive), 'sha256': sha(archive), 'bytes': archive.stat().st_size}
