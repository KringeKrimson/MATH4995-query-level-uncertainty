"""Build a pinned source-only sealed-test notebook. No test data reads/uploads/runs."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser();p.add_argument('--source-commit',required=True);a=p.parse_args();source=subprocess.check_output(['git','rev-parse',a.source_commit],cwd=ROOT,text=True).strip()
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=source:raise ValueError('Pin committed HEAD')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();protocol=json.loads((ROOT/'capstone/phase32/test_workflow/protocol_v1.json').read_text())
    folder=ROOT/'outputs/phase32-test-source-input';folder.mkdir(exist_ok=True);folder.chmod(0o700);bundle=folder/'math4995-g-sealed-test-source.bundle'
    if bundle.exists():raise ValueError('Never replace pinned bundle')
    branch=subprocess.check_output(['git','symbolic-ref','--short','HEAD'],cwd=ROOT,text=True).strip();subprocess.run(['git','bundle','create',str(bundle),branch],cwd=ROOT,check=True);bundle.chmod(0o600)
    receipt={'status':'SEALED_TEST_SOURCE_ONLY_PREPARED_NOT_UPLOADED_OR_EXECUTED','source_commit':source,'bundle_sha256':sha(bundle),'bundle_bytes':bundle.stat().st_size,'cohort_sha256':protocol['cohort_sha256'],'future_test_input_sha256':protocol['test_data_sha256'],'temperature_sha256':protocol['temperature_sha256'],'public_key_sha256':protocol['public_key_sha256'],'analysis_lock_sha256':sha(ROOT/'capstone/phase32/test_workflow/code_analysis_lock_v1.json'),'raw_test_data_opened_or_copied':False,'private_key_included':False,'execution_authorized':False,'unseal_authorized':False}
    (folder/'input_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    old=json.loads((ROOT/'capstone/phase3/MATH4995_kaggle_reference500_v1.ipynb').read_text());environment=[''.join(c['source']) for c in old['cells'] if c['cell_type']=='code'][1]
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(True)})
    md('# MATH4995 — sealed G test2000 v1\nPREPARED ONLY. Separate test GPU approval required before Save & Run All. No test questions/references/outcomes were opened in preparation. One shared greedy128 answer/label/state cache across R0–R3, unchanged final state, frozen reference temperatures. Outputs encrypt before checkpoint writes; private decryption key must NEVER go to Kaggle. No automatic unseal, metric analysis or retry.\n')
    md('## Cell1 — Verify source, future private test input and analysis/public-key lock\nThe raw test export is intentionally not prepared/uploaded yet. Add it only after separate execution authorization.\n')
    code(f'''from pathlib import Path
import hashlib,json,os,subprocess,sys
SOURCE_REF={source!r}
BUNDLE_SHA256={receipt['bundle_sha256']!r}
DATA_SHA256={protocol['test_data_sha256']!r}
COHORT_SHA256={protocol['cohort_sha256']!r}
TEMPERATURE_SHA256={protocol['temperature_sha256']!r}
PUBLIC_KEY_SHA256={protocol['public_key_sha256']!r}
LOCK_SHA256={receipt['analysis_lock_sha256']!r}
REPO=Path('/tmp/math4995-g-sealed-test-source')
VENV=Path('/tmp/math4995-py311')
BASE=Path('/kaggle/working/math4995-g-test2000-sealed-v1')
ARCHIVE=Path('/kaggle/working/math4995-g-test2000-sealed-v1.zip')
RESUME_FROM=''
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
bundles=list(Path('/kaggle/input').rglob('math4995-g-sealed-test-source.bundle'))
inputs=list(Path('/kaggle/input').rglob('reserved-test-input.jsonl'))
if len(bundles)!=1 or len(inputs)!=1:raise RuntimeError('Attach exactly the approved private source/test dataset')
if list(Path('/kaggle/input').rglob('private_key_v1.pem')):raise RuntimeError('Private decryption key must never be attached')
DATA=inputs[0]
assert sha(bundles[0])==BUNDLE_SHA256 and sha(DATA)==DATA_SHA256
if not REPO.exists():
 subprocess.run(['git','clone','--no-checkout',str(bundles[0]),str(REPO)],check=True)
 subprocess.run(['git','-C',str(REPO),'checkout','--detach',SOURCE_REF],check=True)
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==SOURCE_REF
assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
assert sha(REPO/'capstone/phase3/cohort_manifest_v1.json')==COHORT_SHA256
assert sha(REPO/'capstone/phase31/evidence/frozen_temperatures_v1.json')==TEMPERATURE_SHA256
assert sha(REPO/'capstone/phase32/test_workflow/public_key_v1.pem')==PUBLIC_KEY_SHA256
assert sha(REPO/'capstone/phase32/test_workflow/code_analysis_lock_v1.json')==LOCK_SHA256
print('Source/data/key/analysis lock verified. No outcomes printed.')
''')
    md('## Cell2 — Validated isolated inference stack and GPU0, plus storage encryption\n')
    code(environment+"\nsubprocess.run([PYTHON,'-m','pip','install','cryptography==50.0.2'],check=True)\n")
    md('## Cell3 — Restore compatible encrypted checkpoints; archive helpers\n')
    code('''import shutil,zipfile
def compatible(path):
 try:
  i=json.loads(path.read_text())['identity']
  return i['role']=='G_SEALED_TEST_ONLY_2000' and i['cohort_sha256']==COHORT_SHA256 and i['data_sha256']==DATA_SHA256 and i['temperature_sha256']==TEMPERATURE_SHA256 and i['public_key_sha256']==PUBLIC_KEY_SHA256 and i['analysis_lock_sha256']==LOCK_SHA256
 except (OSError,ValueError,KeyError):return False
if not (BASE/'manifest.json').exists():
 candidates=sorted(p.parent for p in Path('/kaggle/input').rglob('manifest.json') if compatible(p))
 if RESUME_FROM:
  source=Path(RESUME_FROM)
  if not compatible(source/'manifest.json'):raise RuntimeError('Incompatible encrypted checkpoint')
 elif len(candidates)>1:raise RuntimeError('Choose one RESUME_FROM explicitly')
 else:source=candidates[0] if candidates else None
 if source is not None:
  if BASE.exists() and any(BASE.iterdir()):raise RuntimeError('No checkpoint merging')
  if source.is_symlink() or any(p.is_symlink() for p in source.rglob('*')):raise RuntimeError('Symlink checkpoint')
  shutil.copytree(source,BASE,dirs_exist_ok=True)
 else:BASE.mkdir(parents=True,exist_ok=True)
def archive_sealed(complete):
 target=ARCHIVE if complete else ARCHIVE.with_name(ARCHIVE.stem+'-partial.zip')
 with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_STORED) as z:
  for p in sorted(BASE.rglob('*')):
   if p.is_file() and not p.is_symlink():z.write(p,Path(BASE.name)/p.relative_to(BASE))
 os.replace(target.with_suffix('.tmp'),target)
 print({'sealed_archive':target.name,'complete_capture':complete,'bytes':target.stat().st_size,'sha256':sha(target)})
 return target
''')
    md('## Cell4 — Metadata lock preflight and pinned tokenizer/config download\nNo model loaded by this cell. Question tokenization is inside the future authorized runner.\n')
    code('''RUNNER=str(REPO/'capstone/phase32/test_workflow/runner.py')
subprocess.run([PYTHON,RUNNER,'metadata-preflight'],env=RUN_ENV,check=True)
download="""
import json,sys
from pathlib import Path
from transformers import AutoTokenizer,AutoConfig
repo=Path(sys.argv[1]);cfg=json.loads((repo/'capstone/triviaqa_v2/protocol.json').read_text())
for cls in [AutoTokenizer,AutoConfig]:cls.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(repo/'.hf-cache'),trust_remote_code=False)
"""
subprocess.run([PYTHON,'-c',download,str(REPO)],env=RUN_ENV,check=True)
''')
    md('## Cell5 — FUTURE authorized test capture: encrypt before committing outputs\nOne generated answer/label/state cache per query. Only counts/chunk progress are public. No AUROC analysis, decryption or adaptive retries.\n')
    code('''try:
 with (BASE/'inference.log').open('a') as log:
  process=subprocess.Popen([PYTHON,'-u',RUNNER,'run','--data',str(DATA),'--out',str(BASE),'--execute-test-gpu'],env=RUN_ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
  result=process.wait()
 if result:raise RuntimeError('Sealed capture stopped. Preserve evidence; no automatic retry/unseal.')
except BaseException:
 archive_sealed(False)
 raise
''')
    md('## Cell6 — Public encrypted-file integrity audit (not scientific unseal validation)\n')
    code('''subprocess.run([PYTHON,RUNNER,'public-audit','--out',str(BASE)],env=RUN_ENV,check=True)
report=json.loads((BASE/'sealed_capture_report.json').read_text())
assert report['records']==2000 and report['chunks']==80 and not report['outcomes_decrypted']
assert report['status']=='SEALED_TEST2000_PUBLIC_INTEGRITY_PASS_PENDING_AUTHORIZED_UNSEAL'
print('All2000 encrypted checkpoints captured. Scientific validation and analysis remain sealed pending separate authorization.')
''')
    md('## Cell7 — Preserve encrypted outputs; STOP before unseal/analysis\n')
    code('''from IPython.display import FileLink,display
archive_sealed(True)
display(FileLink(str(ARCHIVE)))
print('Download encrypted archive/logs. Do not upload private key, decrypt or analyze until separately authorized under the unchanged code/analysis lock.')
''')
    md('## Recovery and sealing limits\nEighty immutable manifests bind chunks25; per-query encrypted directories commit atomically. Resume validates public hashes/bindings and skips committed queries; complete checkpoints allocate no model. Kaggle cannot re-audit encrypted science without the offline private key. Independent scientific validation is deferred until an authorized local unseal. No scientific test PASS or performance result is claimed by public integrity checks. A captured prior output can be restored; staging or corruption requires review. Ordinary exceptions attempt an encrypted partial archive; hard VM loss before output capture can lose unsaved data. Save Version captures /kaggle/working when capture succeeds. Keep private_key_v1.pem offline/private and retain it; without it the ciphertext cannot be recovered.\n')
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'kaggle':{'accelerator':'gpu','isInternetEnabled':True,'isGpuEnabled':True,'sourceType':'notebook'}},'nbformat':4,'nbformat_minor':4}
    target=ROOT/'capstone/phase32/MATH4995_kaggle_test2000_sealed_v1.ipynb';target.write_text(json.dumps(nb,indent=1)+'\n')
    for i,c in enumerate(cells):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    receipt.update(notebook_sha256=sha(target),compiled_code_cells=7,all_cells_unexecuted=True)
    (ROOT/'capstone/phase32/evidence/test_notebook_preparation.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
