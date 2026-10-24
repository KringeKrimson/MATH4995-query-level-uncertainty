"""CPU notebook fixtures: compile, clone pin, restore and archive; no GPU cells."""
import hashlib,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def main():
    path=ROOT/'capstone/phase31/MATH4995_kaggle_development500_v1.ipynb';nb=json.loads(path.read_text());cells=[ ''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    assert nb['nbformat']==4 and len(cells)==7
    assert all(c.get('execution_count') is None and c.get('outputs')==[] for c in nb['cells'] if c['cell_type']=='code')
    for n,s in enumerate(cells):compile(s,f'cell{n+1}','exec')
    old=json.loads((ROOT/'capstone/phase3/MATH4995_kaggle_reference500_v1.ipynb').read_text());assert cells[1]==[ ''.join(c['source']) for c in old['cells'] if c['cell_type']=='code'][1]
    assert '--execute-development-gpu' in cells[4] and 'archive_run(False)' in cells[4] and cells[4].count('subprocess.Popen')==1
    assert all('AutoModelForCausalLM' not in s for s in cells)
    receipt=json.loads((ROOT/'capstone/phase31/evidence/development_notebook_preparation.json').read_text());assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['notebook_sha256']
    folder=ROOT/'outputs/phase31-development-input'
    assert {p.name for p in folder.iterdir()}=={'math4995-g-development-source.bundle','development-questions.jsonl','input_receipt.json'}
    assert not subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-r','--name-only',receipt['source_commit'],'--','outputs/'],text=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);inputs=tmp/'input';inputs.mkdir();dataset=inputs/'private';dataset.symlink_to(folder,target_is_directory=True)
        # rglob does not follow directory symlinks; link individual known files instead.
        dataset.unlink();dataset.mkdir()
        for p in folder.iterdir():(dataset/p.name).symlink_to(p)
        source=cells[0].replace("Path('/kaggle/input')",f'Path({str(inputs)!r})').replace("Path('/tmp/math4995-g-development-source')",f'Path({str(tmp/"source")!r})')
        scope={};exec(compile(source,'cell1-local-clone-fixture','exec'),scope)
        assert scope['SOURCE_REF']==receipt['source_commit']
        restore=cells[2].replace("Path('/kaggle/input')",f'Path({str(inputs)!r})')
        scope.update(BASE=tmp/'out',ARCHIVE=tmp/'out.zip',AUDIT=tmp/'audit.json')
        exec(compile(restore,'cell3-local-fixture','exec'),scope)
        base=scope['BASE'];(base/'staging/fixture').mkdir(parents=True);(base/'staging/fixture/evidence.tmp').write_text('synthetic interrupted query')
        partial=scope['archive_run'](False)
        with zipfile.ZipFile(partial) as z:
            assert z.testzip() is None and 'out/staging/fixture/evidence.tmp' in z.namelist()
        checkpoint=inputs/'captured';checkpoint.mkdir()
        identity={'role':'G_DEVELOPMENT_ONLY_500','cohort_sha256':scope['COHORT_SHA256'],'data_sha256':scope['DATA_SHA256'],'temperature_sha256':scope['TEMPERATURE_SHA256']}
        (checkpoint/'manifest.json').write_text(json.dumps({'identity':identity}));(checkpoint/'fixture.txt').write_text('synthetic captured output')
        scope['BASE']=tmp/'restored';exec(compile(restore,'restore-fixture','exec'),scope)
        assert (scope['BASE']/'fixture.txt').read_text()=='synthetic captured output'
        identity['temperature_sha256']='bad';(checkpoint/'manifest.json').write_text(json.dumps({'identity':identity}))
        scope['BASE']=tmp/'rejected';scope['RESUME_FROM']=str(checkpoint)
        try:exec(compile(restore,'reject-fixture','exec'),scope)
        except RuntimeError:pass
        else:raise AssertionError('Mismatched temperature checkpoint accepted')
    report={'status':'DEVELOPMENT_NOTEBOOK_CPU_FIXTURES_PASS','code_cells_compiled':7,'all_cells_unexecuted_in_delivered_notebook':True,'environment_cell_byte_identical_to_successful_reference':True,'local_private_source_clone_detached_pin_and_cohort_temperature_checks':True,'private_input_exact_files_no_raw_test_data':True,'synthetic_captured_restore_and_temperature_mismatch_rejection':True,'synthetic_partial_archive_preserves_staging_evidence':True,'GPU_cells_executed':False,'development_inference':False,'test_data_opened':False,'nbformat_library_validation':'Not available in local environment; JSON/schema structure, compilation and executed CPU fixtures checked directly.'}
    (ROOT/'capstone/phase31/evidence/development_notebook_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
