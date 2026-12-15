"""Independent archive/ciphertext gate. Does not load a private key or decrypt."""
import argparse,base64,hashlib,json,stat,struct,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':')).encode()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--expected-bytes',type=int,required=True);p.add_argument('--extract-to',type=Path,required=True);p.add_argument('--saved-notebook',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    assert a.archive.stat().st_size==a.expected_bytes and sha(a.archive)==a.expected_sha
    if a.extract_to.exists():raise ValueError('Fresh extraction directory required; no merge')
    a.extract_to.mkdir(parents=True,mode=0o700)
    with zipfile.ZipFile(a.archive) as z:
        names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
        for item in z.infolist():
            path=Path(item.filename);assert not path.is_absolute() and '..' not in path.parts and not stat.S_ISLNK(item.external_attr>>16)
            assert path.parts[0]=='math4995-g-test2000-sealed-v1'
            assert 'private_key_v1.pem' not in path.parts
        z.extractall(a.extract_to)
    base=a.extract_to/'math4995-g-test2000-sealed-v1'
    manifest=json.loads((base/'manifest.json').read_text());ident=manifest['identity']
    cohort=json.loads((ROOT/'capstone/phase3/cohort_manifest_v1.json').read_text());ids=[e['question_id'] for e in cohort['assignments'] if e['partition']=='sealed_test'];assert len(ids)==len(set(ids))==2000
    lockpath=ROOT/'capstone/phase32/test_workflow/code_analysis_lock_v1.json';protocol=json.loads((ROOT/'capstone/phase32/test_workflow/protocol_v1.json').read_text())
    for key in ['data_sha256','cohort_sha256','temperature_sha256','public_key_sha256']:
        expected=protocol['test_data_sha256' if key=='data_sha256' else key];assert ident[key]==expected
    assert ident['analysis_lock_sha256']==sha(lockpath) and ident['role']=='G_SEALED_TEST_ONLY_2000'
    assert {x.name for x in (base/'records').iterdir()}==set(ids)
    runtime=json.loads((base/'provenance/runtime.json').read_text());assert runtime['git_commit']=='327dfd84634dbb2d16d290e91fbc9742d097c639'
    assert runtime['run_type']=='Batch' and runtime['cuda_visible_devices']=='0' and runtime['CPU_threads']==1 and not runtime['working_tree_status']
    assert len(manifest['sessions'])==1 and manifest['sessions'][0]['model_allocations']==1 and manifest['sessions'][0]['pending']==2000 and 'T4' in manifest['sessions'][0]['gpu']
    for rel,digest in ident['source_sha256'].items():assert sha(ROOT/rel)==digest==sha(base/'provenance/source'/rel)
    assert sha(base/'provenance/modeling_phi3.py')==ident['phi3_library_sha256']
    receipts={};nonces=set();wrapped=set();identity_sha=hashlib.sha256(canonical(ident)).hexdigest();magic=b'MATH4995-SEALED-TEST-V1\n'
    for qid in ids:
        folder=base/'records'/qid;assert {f.name for f in folder.iterdir()}=={'payload.sealed','receipt.json'}
        blob=(folder/'payload.sealed').read_bytes();r=json.loads((folder/'receipt.json').read_text());assert blob.startswith(magic)
        n=struct.unpack('>I',blob[len(magic):len(magic)+4])[0];assert 0<n<65536 and len(blob)>len(magic)+4+n+16
        header=json.loads(blob[len(magic)+4:len(magic)+4+n]);assert set(header)=={'version','binding','public_key_sha256','nonce','wrapped_key'}
        binding={'scope':'G_SEALED_TEST_ONLY_2000','question_id':qid,'run_identity_sha256':identity_sha,'analysis_lock_sha256':sha(lockpath)}
        assert header['version']==1 and header['binding']==binding and header['public_key_sha256']==protocol['public_key_sha256']
        nonce=base64.b64decode(header['nonce'],validate=True);key=base64.b64decode(header['wrapped_key'],validate=True);assert len(nonce)==12 and len(key)==384 and nonce not in nonces and key not in wrapped;nonces.add(nonce);wrapped.add(key)
        assert r=={'question_id':qid,'sealed_sha256':hashlib.sha256(blob).hexdigest(),'bytes':len(blob),'binding':binding,'validated_before_sealing':True};receipts[qid]=r
    assert {x.name for x in (base/'chunks').iterdir()}=={f'chunk-{i:03d}.json' for i in range(80)}
    for i in range(80):assert json.loads((base/'chunks'/f'chunk-{i:03d}.json').read_text())=={'index':i,'records':{q:receipts[q] for q in ids[25*i:25*(i+1)]}}
    assert not list((base/'staging').glob('*'))
    log=(base/'inference.log').read_text();assert all(f'Committed sealed test chunk {i} of80' in log for i in range(1,81)) and 'Traceback' not in log
    assert not any(k in log for k in ['"generated_answer":','"scientific_scores":','"correct":','"generated_token_ids":'])
    notebook=json.loads(next(a.saved_notebook.glob('*.ipynb')).read_text());prepared=json.loads((ROOT/'capstone/phase33/MATH4995_kaggle_test2000_recovery_v1.1.ipynb').read_text());codes=lambda n:[''.join(c['source']).strip() for c in n['cells'] if c['cell_type']=='code'];assert codes(notebook)==codes(prepared)
    settings=json.loads((a.saved_notebook/'kernel-metadata.json').read_text());assert settings['is_private'] and settings['enable_gpu'] and settings['dataset_sources']==['sushobhanrai/math4995-test2000-recovery-327dfd8']
    result={'status':'INDEPENDENT_ENCRYPTED_CAPTURE_GATE_PASS','records':2000,'chunks':80,'archive_sha256':sha(a.archive),'archive_bytes':a.archive.stat().st_size,'archive_members':len(names),'exact_reserved_membership':True,'archive_crc_paths_duplicates':True,'all_ciphertext_receipts_and_binding_headers':True,'unique_nonce_and_wrapped_key_counts':[len(nonces),len(wrapped)],'source_runtime_and_scientific_lock':True,'single_batch_T4_model_allocation':True,'saved_code_cells_identical':True,'private_dataset_and_notebook_metadata':True,'no_plaintext_outcome_record_files_or_log_fields':True,'private_key_loaded':False,'outcomes_decrypted':False,'scientific_outcome_validation':'pending authorized local unseal','amended_lock_sha256':sha(lockpath)}
    a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
