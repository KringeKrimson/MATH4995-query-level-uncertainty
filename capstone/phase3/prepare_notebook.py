"""Build the pinned reference-only notebook from a verified local input receipt."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
    receipt=json.loads((ROOT/'outputs/phase3-reference-input/input_receipt.json').read_text())
    old=json.loads((ROOT/'capstone/triviaqa_v2/MATH4995_kaggle_debug32_v2.ipynb').read_text())
    oldcode=[''.join(c['source']) for c in old['cells'] if c['cell_type']=='code']
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(True)})
    md('# MATH4995 — G reference500 v1: assessment only\nPREPARED ONLY. The next explicit approval must authorize the 500 unlabeled reference queries before Save Version → Save & Run All. No answer generation, correctness labels, development/test inference or test unsealing. One visible T4.\n')
    md('## Cell 1 — Verify private source and label-free reference input\n')
    code(f'''from pathlib import Path
import json,os,subprocess,sys,hashlib,time
SOURCE_REF={receipt['source_commit']!r}
BUNDLE_SHA256={receipt['bundle_sha256']!r}
DATA_SHA256={receipt['reference_data_sha256']!r}
COHORT_SHA256={receipt['cohort_manifest_sha256']!r}
REPO=Path('/tmp/math4995-g-reference-source')
VENV=Path('/tmp/math4995-py311')
BASE=Path('/kaggle/working/math4995-g-reference-v1')
ARCHIVE=Path('/kaggle/working/math4995-g-reference-v1.zip')
AUDIT=Path('/kaggle/working/reference-independent-audit.json')
RESUME_FROM=''
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
bundles=list(Path('/kaggle/input').rglob('math4995-g-reference-source.bundle'))
inputs=list(Path('/kaggle/input').rglob('reference-questions.jsonl'))
if len(bundles)!=1 or len(inputs)!=1: raise RuntimeError('Attach exactly one pinned private source/reference dataset')
bundle=bundles[0];DATA=inputs[0]
assert sha(bundle)==BUNDLE_SHA256 and sha(DATA)==DATA_SHA256
if not REPO.exists():
 subprocess.run(['git','clone','--no-checkout',str(bundle),str(REPO)],check=True)
 subprocess.run(['git','-C',str(REPO),'checkout','--detach',SOURCE_REF],check=True)
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==SOURCE_REF
assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
assert sha(REPO/'capstone/phase3/cohort_manifest_v1.json')==COHORT_SHA256
print('Verified source and 500 label-free reference queries. No sealed data supplied.')
''')
    md('## Cell 2 — Validated isolated environment and GPU-0 preflight\n')
    code(oldcode[1])
    md('## Cell 3 — Optional compatible checkpoint restore\n')
    code('''import shutil
def compatible(path):
 try:
  identity=json.loads(path.read_text())['identity']
  return identity['role']=='G_REFERENCE_ONLY_500' and identity['cohort_sha256']==COHORT_SHA256 and identity['data_sha256']==DATA_SHA256
 except (OSError,ValueError,KeyError):return False
if not (BASE/'manifest.json').exists():
 candidates=sorted(p.parent for p in Path('/kaggle/input').rglob('manifest.json') if compatible(p))
 if RESUME_FROM:
  source=Path(RESUME_FROM)
  if not compatible(source/'manifest.json'):raise RuntimeError('Incompatible reference checkpoint')
 elif len(candidates)>1:raise RuntimeError('Multiple compatible checkpoints; choose RESUME_FROM explicitly')
 else:source=candidates[0] if candidates else None
 if source is not None:
  if BASE.exists() and any(BASE.iterdir()):raise RuntimeError('Refusing to merge checkpoints')
  if any(p.is_symlink() for p in source.rglob('*')):raise RuntimeError('Symlink checkpoint')
  shutil.copytree(source,BASE,dirs_exist_ok=True)
  print('Restored immutable reference checkpoint')
 else:BASE.mkdir(parents=True,exist_ok=True);print('Fresh reference-only run')
else:print('Existing writable checkpoint; runner will verify exact identity')
''')
    md('## Cell 4 — Tokenizer-only verification of all 500 reference queries\n')
    code('''download="""
import json,sys
from pathlib import Path
from transformers import AutoTokenizer,AutoConfig
repo=Path(sys.argv[1]);cfg=json.loads((repo/'capstone/triviaqa_v2/protocol.json').read_text())
for cls in [AutoTokenizer,AutoConfig]:
 cls.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(repo/'.hf-cache'),trust_remote_code=False)
"""
subprocess.run([PYTHON,'-c',download,str(REPO)],env=RUN_ENV,check=True)
RUNNER=str(REPO/'capstone/extension_g/reference.py')
subprocess.run([PYTHON,RUNNER,'preflight','--data',str(DATA),'--out',str(BASE)],env=RUN_ENV,check=True)
print(json.loads((BASE/'preflight.json').read_text())['status'])
''')
    md('## Cell 5 — Authorized reference assessment-prefill extraction (GPU)\nRun this only after the next approval. No generation or correctness evaluation occurs. Atomic query commits, immutable chunks of25; no automatic second saved job.\n')
    code('''command=[PYTHON,'-u',RUNNER,'run','--data',str(DATA),'--out',str(BASE),'--execute-reference-gpu']
with (BASE/'inference.log').open('a') as log:
 process=subprocess.Popen(command,env=RUN_ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:
  log.write(line);log.flush();print(line,end='',flush=True)
 result=process.wait()
if result:raise RuntimeError('Reference run stopped; preserve output/staging/logs. Do not retry or alter protocol automatically.')
''')
    md('## Cell 6 — Separate CPU audit of every query, chunk and temperature\n')
    code('''subprocess.run([PYTHON,RUNNER,'audit','--data',str(DATA),'--out',str(BASE),'--audit-report',str(AUDIT)],env=RUN_ENV,check=True)
report=json.loads(AUDIT.read_text())
assert report['status']=='REFERENCE_500_CPU_AUDIT_PASS' and report['records']==500
assert report['answers_generated']==report['correctness_labels_used']==0
print(json.dumps(report,indent=2))
''')
    md('## Cell 7 — Archive once, preserve saved-version outputs\n')
    code('''import zipfile
from IPython.display import FileLink,display
status=json.loads((BASE/'execution_status.json').read_text())
assert status['status']=='REFERENCE_EXTRACTION_COMPLETE_REVIEW_REQUIRED' and status['records']==500
fit=json.loads((BASE/'frozen_temperatures_v1.json').read_text())
assert fit['kind']=='FROZEN_REFERENCE_500' and len(fit['query_ids'])==500 and not fit['labels_used']
assert fit['temperatures_applied_float32'][-1]==1
assert len(list((BASE/'chunks').glob('*.zip')))==20
with zipfile.ZipFile(ARCHIVE.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as archive:
 for path in sorted(BASE.rglob('*')):
  if path.is_file() and not path.is_symlink() and 'staging' not in path.relative_to(BASE).parts and not path.name.endswith('.tmp'):
   archive.write(path,Path(BASE.name)/path.relative_to(BASE))
 archive.write(AUDIT,AUDIT.name)
os.replace(ARCHIVE.with_suffix('.tmp'),ARCHIVE)
print({'archive_bytes':ARCHIVE.stat().st_size,'archive_sha256':sha(ARCHIVE),'reference_temperature_sha256':sha(BASE/'frozen_temperatures_v1.json')})
display(FileLink(str(ARCHIVE)))
print('Reference extraction only. Download, independently review and lock temperatures before any new authorization for development/test.')
''')
    md('## Recovery and scope\nSaved-version output captures /kaggle/working when successful. Browser disconnect does not stop a batch job. Hard VM loss before output capture can lose unsaved files. Attach a captured prior reference-v1 output and the same private source/reference input to resume; exact identity and every committed record are checked. Staged or corrupt records require CPU review. Complete checkpoints allocate no model. No held-out outcomes are computed or unsealed here.\n')
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'kaggle':{'accelerator':'gpu','isInternetEnabled':True,'isGpuEnabled':True,'sourceType':'notebook'}},'nbformat':4,'nbformat_minor':4}
    dest=ROOT/'capstone/phase3/MATH4995_kaggle_reference500_v1.ipynb';dest.write_text(json.dumps(notebook,indent=1)+'\n')
    for n,c in enumerate(cells):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{n}','exec')
    result=dict(receipt,status='PREPARED_CPU_PASS_NO_REFERENCE_GPU_RUN',notebook_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),compiled_code_cells=sum(c['cell_type']=='code' for c in cells),reference_only=True,source_bundle_verified=True)
    (ROOT/'capstone/phase3/evidence/notebook_preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
