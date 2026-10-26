"""Qwen held-out public integrity gate, then separately flagged local unseal/audit.

No inference, network access or statistical outcome analysis. The private key is
opened only after the complete public gate passes again in the same process.
"""
import argparse
import base64
import hashlib
import json
import os
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from safetensors.torch import load_file
from cryptography.hazmat.primitives import serialization
from capstone.phase4b import adapter as a,workflow as w
from capstone.phase32.test_workflow import sealing as seal
from capstone.extension_g import checkpoints as cp

LOCK_SHA='38415af7fe32a76a61807e79702096cfe8cb2f04700dc17d77b94e4bc98d4826'
DATA_SHA='4d0d1794dd3c513e1f7b740ca323d944c2f63c2ba7a6da29e66afdca0b2ad899'
SOURCE='40a3c9b35aec125aaf325cdee7c4a17950399269'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def archive_gate(archive,receipt,destination):
    receipt=json.loads(receipt.read_text())
    assert sha(archive)==receipt['archive_sha256'] and archive.stat().st_size==receipt['archive_bytes']
    assert receipt['analysis_lock_sha256']==LOCK_SHA
    with zipfile.ZipFile(archive) as z:
        names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
        for member in z.infolist():
            p=PurePosixPath(member.filename)
            assert p.parts and not p.is_absolute() and '..' not in p.parts
            assert p.parts[0]=='math4995-qwen-test2000-sealed-v1' and not stat.S_ISLNK(member.external_attr>>16)
            assert 'private_key_v1.pem' not in p.parts
        assert sum(x.file_size for x in z.infolist())<8*2**30
        if not destination.exists():
            destination.mkdir(mode=0o700,parents=True);z.extractall(destination)
        else:
            # Existing extraction is read-only verified; never merge or overwrite.
            expected={str(p.relative_to(destination)) for p in destination.rglob('*') if p.is_file()}
            assert expected==set(names)
            for name in names:assert sha(destination/name)==hashlib.sha256(z.read(name)).hexdigest()
    return destination/'math4995-qwen-test2000-sealed-v1',dict(archive_sha256=receipt['archive_sha256'],archive_bytes=receipt['archive_bytes'],archive_members=len(names),CRC_paths_and_unique_members=True)


def code_sources(notebook):
    n=json.loads(notebook.read_text())
    return [''.join(c['source']) if isinstance(c['source'],list) else c['source'] for c in n['cells']]


def public_gate(args):
    assert sha(ROOT/'capstone/phase4b/analysis_lock_v1.json')==LOCK_SHA and sha(args.data)==DATA_SHA
    base,archive=archive_gate(args.archive,args.receipt,args.extract_to)
    report=w.audit(base,args.data,'sealed_test')
    cfg,lock,rows=w.rows_for(args.data,'sealed_test');ident=w.identity(args.data,'sealed_test')
    assert len(rows)==len({r['question_id'] for r in rows})==2000
    assert ident['source_sha256']==lock['source_sha256']
    manifest=json.loads((base/'manifest.json').read_text());runtime=json.loads((base/'provenance/runtime.json').read_text())
    assert len(manifest['sessions'])==1 and manifest['sessions'][0]['model_allocations']==1 and manifest['sessions'][0]['pending']==2000
    assert 'T4' in runtime['device'] and runtime['tf32'] is False and runtime['seed']==4995
    assert manifest['sessions'][0]['loading_peak_reserved_bytes']<13*2**30
    context=load_file(str(base/'provenance/context.safetensors'));development=load_file(str(args.development_capture/'provenance/context.safetensors'))
    assert context['head'].dtype==context['gamma'].dtype==torch.float16
    assert torch.equal(context['head'],development['head']) and torch.equal(context['gamma'],development['gamma'])
    meta=json.loads((base/'provenance/context.json').read_text())
    assert meta['head_tied'] and meta['head_sha256']==a.tensor_sha(context['head']) and meta['gamma_sha256']==a.tensor_sha(context['gamma'])
    assert sha(ROOT/'capstone/phase4b/public_key_v1.pem')==ident['public_key_sha256']
    assert set(p.name for p in (base/'chunks').iterdir())=={f'chunk-{i:03d}.json' for i in range(80)}
    assert not any((base/'staging').glob('*'))
    nonces=set();wrapped=set()
    for row in rows:
        q=row['question_id'];receipt=w.sealed_receipt(base,q,ident)
        blob=(base/'records'/q/'payload.sealed').read_bytes();h,_,_=seal.header(blob)
        assert set(h)=={'version','binding','public_key_sha256','nonce','wrapped_key'} and h['version']==1
        nonce=base64.b64decode(h['nonce'],validate=True);key=base64.b64decode(h['wrapped_key'],validate=True)
        assert len(nonce)==12 and len(key)==384 and nonce not in nonces and key not in wrapped
        nonces.add(nonce);wrapped.add(key)
        assert receipt['validated_before_sealing']
    expected_files={'manifest.json','preflight.json','inference.log','progress.json','validation_report.json'}
    for p in base.rglob('*'):
        assert not p.is_symlink()
        if p.is_file():
            rel=p.relative_to(base)
            assert rel.parts[0] in {'records','chunks','provenance'} or str(rel) in expected_files
            if rel.parts[0]=='provenance':assert rel.name not in {'record.json','states.pt','private_key_v1.pem'}
    log=(base/'inference.log').read_text();native=args.native_log.read_text()
    assert all(f'Committed Qwen chunk {i}\n' in log for i in range(1,81)) and 'Traceback' not in log
    for text in [log,native]:
        assert not any(field in text for field in ['"generated_answer":','"scientific_scores":','"correct":','"generated_token_ids":'])
    assert code_sources(args.saved_notebook)==code_sources(args.execution_notebook)
    codes='\n'.join(code_sources(args.saved_notebook))
    assert 'AUTHORIZED_TEST2000=True' in codes and SOURCE in codes and '--execute-test-gpu' in codes and '--execute-development-gpu' not in codes
    for name,digest in cfg['model']['metadata_sha256'].items():assert sha(base/'provenance/model_metadata'/name)==digest
    result=dict(report,**archive,status='QWEN_TEST2000_PRE_UNSEAL_PUBLIC_GATE_PASS',unique_nonce_count=len(nonces),unique_wrapped_key_count=len(wrapped),
                one_T4_batch_model_allocation=True,head_gamma_identical_to_development=True,saved_cell_sources_identical=True,
                execution_notebook_sha256=sha(args.execution_notebook),saved_notebook_sha256=sha(args.saved_notebook),
                no_plaintext_outcome_files_or_log_fields=True,private_key_loaded=False,outcomes_decrypted=False)
    return base,rows,context,result


def unseal(args,base,rows,context,gate):
    assert args.execute_local_unseal, 'Explicit local-unseal flag required'
    # The caller has just repeated the full integrity gate before this key access.
    assert stat.S_IMODE(args.private_key.stat().st_mode) in [0o400,0o600]
    assert stat.S_IMODE(args.private_key.parent.stat().st_mode)==0o700
    pem=args.private_key.read_bytes();key=serialization.load_pem_private_key(pem,password=None)
    public=key.public_key().public_bytes(serialization.Encoding.PEM,serialization.PublicFormat.SubjectPublicKeyInfo)
    ident=w.identity(args.data,'sealed_test')
    assert hashlib.sha256(public).hexdigest()==ident['public_key_sha256']
    tok=a.tokenizer(base/'provenance/model_metadata')
    out=args.unseal_to
    out.mkdir(parents=True,mode=0o700,exist_ok=True);out.chmod(0o700)
    binding_record=dict(archive_sha256=gate['archive_sha256'],analysis_lock_sha256=LOCK_SHA,data_sha256=DATA_SHA)
    receipt=out/'unseal_binding.json'
    if receipt.exists():assert json.loads(receipt.read_text())==binding_record
    else:a.write_json(receipt,binding_record)
    completed=[]
    try:
        for row in rows:
            q=row['question_id'];pair=cp.load_record(out,q)
            if pair is None:
                raw=seal.unseal((base/'records'/q/'payload.sealed').read_bytes(),pem,w.binding(ident,q));record,tensors=seal.unpack(raw)
                w.validate_record(row,record,tensors,context['head'],context['gamma'],tok)
                cp.save_record(out,q,record,tensors)
            else:
                record,tensors=pair;w.validate_record(row,record,tensors,context['head'],context['gamma'],tok)
            assert record['peak_cuda_reserved_bytes']<13*2**30
            completed.append(q)
            del tensors,record
        assert len(completed)==2000 and set(p.name for p in (out/'records').iterdir())==set(completed)
    except Exception as ex:
        a.write_json(out/'scientific_failure.json',dict(status='STOP_SCIENTIFIC_VALIDATION_FAILURE_NO_STATISTICAL_ANALYSIS',completed=len(completed),exception_type=type(ex).__name__))
        raise
    result=dict(status='QWEN_TEST2000_LOCAL_UNSEAL_ALL_RECORD_SCIENTIFIC_AUDIT_PASS',records=2000,
                archive_sha256=gate['archive_sha256'],analysis_lock_sha256=LOCK_SHA,
                public_integrity_passed_before_key_access=True,all_records_authenticated_and_scientifically_validated=True,
                model_inference=False,partial_result_analysis=False,plaintext_exported=False,private_key_exported=False)
    a.write_json(out/'validated_unseal_receipt.json',result)
    for p in out.rglob('*'):
        p.chmod(0o700 if p.is_dir() else 0o600)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['archive','receipt','extract-to','data','saved-notebook','execution-notebook','native-log','development-capture','report']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--execute-local-unseal',action='store_true');p.add_argument('--private-key',type=Path);p.add_argument('--unseal-to',type=Path)
    args=p.parse_args();torch.set_num_threads(1)
    base,rows,context,result=public_gate(args);a.write_json(args.report,result);print(json.dumps(result,indent=2),flush=True)
    if args.execute_local_unseal:
        assert args.private_key is not None and args.unseal_to is not None
        print(json.dumps(unseal(args,base,rows,context,result),indent=2),flush=True)


if __name__=='__main__':main()
