"""Compile and execute source-clone/restore/archive fixtures; no real test input."""
import hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def main():
    forbidden=os.path.realpath(ROOT/'outputs/research-cohort-v1/sealed/sealed_test.jsonl')
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.path.realpath(args[0])==forbidden:raise AssertionError('No reserved test source access')
    sys.addaudithook(guard)
    nbpath=ROOT/'capstone/phase32/MATH4995_kaggle_test2000_sealed_v1.ipynb';nb=json.loads(nbpath.read_text());cells=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];assert len(cells)==7 and nb['nbformat']==4
    assert all(c['execution_count'] is None and c['outputs']==[] for c in nb['cells'] if c['cell_type']=='code')
    for i,c in enumerate(cells):compile(c,f'cell{i+1}','exec')
    receipt=json.loads((ROOT/'capstone/phase32/evidence/test_notebook_preparation.json').read_text());folder=ROOT/'outputs/phase32-test-source-input';assert {p.name for p in folder.iterdir()}=={'math4995-g-sealed-test-source.bundle','input_receipt.json'}
    assert hashlib.sha256(nbpath.read_bytes()).hexdigest()==receipt['notebook_sha256']
    assert '--execute-test-gpu' in cells[4] and '--authorize-unseal-results' not in ''.join(cells) and '--authorize-test-analysis' not in ''.join(cells)
    assert not subprocess.check_output(['git','ls-tree','-r','--name-only',receipt['source_commit'],'--','outputs/'],cwd=ROOT,text=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);inputs=tmp/'input';inputs.mkdir();(inputs/'math4995-g-sealed-test-source.bundle').symlink_to(folder/'math4995-g-sealed-test-source.bundle');data=inputs/'reserved-test-input.jsonl';data.write_text('SYNTHETIC_INPUT_CHECKSUM_FIXTURE_ONLY\n')
        # Substitute ONLY the synthetic input hash for this CPU fixture. The
        # delivered notebook keeps the real reserved checksum unchanged.
        source=cells[0].replace("Path('/kaggle/input')",f'Path({str(inputs)!r})').replace("Path('/tmp/math4995-g-sealed-test-source')",f'Path({str(tmp/"source")!r})').replace('DATA_SHA256='+repr(receipt['future_test_input_sha256']),'DATA_SHA256='+repr(hashlib.sha256(data.read_bytes()).hexdigest()))
        scope={};exec(compile(source,'synthetic-input-source-clone-fixture','exec'),scope)
        assert scope['SOURCE_REF']==receipt['source_commit']
        scope.update(BASE=tmp/'sealed-out',ARCHIVE=tmp/'sealed-out.zip')
        helper=cells[2].replace("Path('/kaggle/input')",f'Path({str(inputs)!r})');exec(compile(helper,'encrypted-restore-helper-fixture','exec'),scope)
        base=scope['BASE'];(base/'staging/fixture').mkdir(parents=True);(base/'staging/fixture/payload.sealed').write_bytes(b'SYNTHETIC_ENCRYPTED_STAGING_FIXTURE')
        archive=scope['archive_sealed'](False)
        with zipfile.ZipFile(archive) as z:assert z.testzip() is None and 'sealed-out/staging/fixture/payload.sealed' in z.namelist()
        checkpoint=inputs/'captured';checkpoint.mkdir();ident={'role':'G_SEALED_TEST_ONLY_2000','cohort_sha256':scope['COHORT_SHA256'],'data_sha256':scope['DATA_SHA256'],'temperature_sha256':scope['TEMPERATURE_SHA256'],'public_key_sha256':scope['PUBLIC_KEY_SHA256'],'analysis_lock_sha256':scope['LOCK_SHA256']};(checkpoint/'manifest.json').write_text(json.dumps({'identity':ident}));(checkpoint/'fixture.sealed').write_bytes(b'SYNTHETIC')
        scope['BASE']=tmp/'restored';exec(compile(helper,'restore-fixture','exec'),scope);assert (scope['BASE']/'fixture.sealed').read_bytes()==b'SYNTHETIC'
        ident['analysis_lock_sha256']='changed';(checkpoint/'manifest.json').write_text(json.dumps({'identity':ident}));scope['BASE']=tmp/'rejected';scope['RESUME_FROM']=str(checkpoint)
        try:exec(compile(helper,'reject-changed-lock-fixture','exec'),scope)
        except RuntimeError:pass
        else:raise AssertionError('Changed analysis lock accepted')
        (inputs/'private_key_v1.pem').write_text('SYNTHETIC_PRIVATE_KEY_ATTACHMENT_PROBE_NOT_A_REAL_KEY')
        try:exec(compile(source,'reject-private-key-attachment','exec'),{})
        except RuntimeError:pass
        else:raise AssertionError('Private-key attachment accepted')
    report={'status':'SEALED_TEST_NOTEBOOK_CPU_FIXTURES_PASS','compiled_code_cells':7,'all_delivered_cells_unexecuted':True,'source_clone_detached_commit_public_key_cohort_temperature_analysis_lock_checks':True,'synthetic_input_hash_substitution_only_in_fixture':True,'encrypted_restore_changed_lock_rejection_and_partial_archive_staging':True,'private_key_attachment_rejected':True,'no_unseal_or_test_analysis_cell':True,'source_only_input_no_raw_test_data_or_private_key':True,'real_reserved_test_source_open_blocked':True,'actual_test_GPU_or_unseal':False,'nbformat_library_validation':'Unavailable; direct JSON/structure checks, compilation and executed CPU fixtures used.'}
    (ROOT/'capstone/phase32/evidence/test_notebook_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
