"""Atomic per-query directories and immutable bounded chunk archives."""
import hashlib,json,os,shutil,zipfile
from pathlib import Path
import torch
from capstone.kaggle.support import sha,write_json

def load_record(base,qid):
    if not qid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in qid):raise ValueError('Unsafe query ID')
    folder=Path(base)/'records'/qid
    if not folder.exists():return None
    record=json.loads((folder/'record.json').read_text())
    if record['question_id']!=qid or sha(folder/'states.pt')!=record['tensor_sha256']:raise ValueError('Corrupt committed query')
    return record,torch.load(folder/'states.pt',map_location='cpu',weights_only=True)

def save_record(base,qid,record,tensors):
    base=Path(base)
    if load_record(base,qid) is not None:raise ValueError('Never overwrite committed query')
    stage=base/'staging'/qid;target=base/'records'/qid
    if stage.exists():raise ValueError('Interrupted uncommitted query; preserve/review staging before retry')
    stage.mkdir(parents=True);target.parent.mkdir(parents=True,exist_ok=True)
    torch.save(tensors,stage/'states.pt');record=dict(record,tensor_sha256=sha(stage/'states.pt'))
    write_json(stage/'record.json',record)
    os.replace(stage,target)
    return record

def pack_chunk(base,index,ids):
    base=Path(base);checks={}
    for qid in ids:
        pair=load_record(base,qid)
        if pair is None:raise ValueError('Incomplete chunk')
        checks[qid]={'record_sha256':sha(base/'records'/qid/'record.json'),'tensor_sha256':pair[0]['tensor_sha256']}
    dest=base/'chunks'/f'chunk-{index:03d}.zip';side=dest.with_suffix('.json')
    if dest.exists() and not side.exists():
        # A crash between atomic zip rename and sidecar write needs only CPU
        # verification/reindexing of already committed records, never inference.
        expected={str(p.relative_to(base)):sha(p) for qid in ids for p in (base/'records'/qid).iterdir()}
        with zipfile.ZipFile(dest) as z:
            if z.testzip() is not None or set(z.namelist())!=set(expected) or any(hashlib.sha256(z.read(n)).hexdigest()!=d for n,d in expected.items()):raise ValueError('Interrupted archive does not match committed records')
        write_json(side,{'index':index,'queries':checks,'archive_sha256':sha(dest),'archive_bytes':dest.stat().st_size,'recovered_sidecar_without_inference':True})
    if dest.exists() or side.exists():
        meta=json.loads(side.read_text())
        if not dest.exists() or sha(dest)!=meta['archive_sha256'] or meta['queries']!=checks:raise ValueError('Existing chunk identity/corruption')
        return meta
    dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for qid in ids:
            for p in sorted((base/'records'/qid).iterdir()):z.write(p,p.relative_to(base))
    os.replace(temp,dest)
    meta={'index':index,'queries':checks,'archive_sha256':sha(dest),'archive_bytes':dest.stat().st_size}
    write_json(side,meta);return meta

def restore(source,dest):
    source,dest=Path(source),Path(dest)
    if dest.exists() and any(dest.iterdir()):raise ValueError('Restore only into empty output; never merge')
    if source.is_symlink() or any(p.is_symlink() for p in source.rglob('*')):raise ValueError('Symlink checkpoint')
    shutil.copytree(source,dest,dirs_exist_ok=True)

def verify_chunk(base,index,ids):
    """Read-only archive verification for downloaded outputs; no repair/write."""
    base=Path(base);dest=base/'chunks'/f'chunk-{index:03d}.zip';meta=json.loads(dest.with_suffix('.json').read_text())
    expected={qid:{'record_sha256':sha(base/'records'/qid/'record.json'),'tensor_sha256':json.loads((base/'records'/qid/'record.json').read_text())['tensor_sha256']} for qid in ids}
    if meta['index']!=index or meta['queries']!=expected or meta['archive_sha256']!=sha(dest):raise ValueError('Chunk archive provenance/corruption')
    return meta
