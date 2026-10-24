"""Prepare local private development inputs/notebook; never upload or execute GPU cells."""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source-commit',required=True);args=parser.parse_args()
    source=subprocess.check_output(['git','-C',str(ROOT),'rev-parse',args.source_commit],text=True).strip()
    lock=json.loads((ROOT/'capstone/phase31/development_protocol_v1.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    folder=ROOT/'outputs/phase31-development-input';folder.mkdir(parents=True,exist_ok=True);folder.chmod(0o700)
    bundle=folder/'math4995-g-development-source.bundle';data=folder/'development-questions.jsonl'
    if bundle.exists():raise ValueError('Refusing to overwrite a pinned private bundle')
    # A named branch is required by Git bundle; require exactly the selected HEAD.
    if subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()!=source:raise ValueError('Use committed HEAD for source pin')
    branch=subprocess.check_output(['git','-C',str(ROOT),'symbolic-ref','--short','HEAD'],text=True).strip()
    subprocess.run(['git','-C',str(ROOT),'bundle','create',str(bundle),branch],check=True)
    subprocess.run(['git','-C',str(ROOT),'bundle','verify',str(bundle)],check=True,capture_output=True)
    original=ROOT/'outputs/research-cohort-v1/sealed/development.jsonl'
    if sha(original)!=lock['data_sha256']:raise ValueError('Frozen development export mismatch')
    shutil.copyfile(original,data);bundle.chmod(0o600);data.chmod(0o600)
    receipt={'status':'DEVELOPMENT_PREPARED_ONLY_NOT_UPLOADED_OR_EXECUTED','source_commit':source,'bundle_sha256':sha(bundle),'bundle_bytes':bundle.stat().st_size,'development_data_sha256':sha(data),'cohort_manifest_sha256':lock['cohort_manifest_sha256'],'temperature_sha256':lock['temperature_sha256'],'raw_test_data_included':False,'execution_authorized':False}
    (folder/'input_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');(folder/'input_receipt.json').chmod(0o600)
    old=json.loads((ROOT/'capstone/phase3/MATH4995_kaggle_reference500_v1.ipynb').read_text())
    envcode=[''.join(c['source']) for c in old['cells'] if c['cell_type']=='code'][1]
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(True)})
    md('# MATH4995 — G development500 v1\nPREPARED ONLY. Do not execute until separately authorized. Exactly500 development questions, one greedy128 continuation and one assessment cache per query shared across R0–R3. Frozen reference temperatures from successful Kaggle version361650788. No test2000 input or inference. No automatic retries or method selection.\n')
    md('## Cell 1 — Verify private source/development data and immutable temperatures\n')
    code(f'''from pathlib import Path
import hashlib,json,os,subprocess,sys,time
SOURCE_REF={source!r}
BUNDLE_SHA256={receipt['bundle_sha256']!r}
DATA_SHA256={lock['data_sha256']!r}
COHORT_SHA256={lock['cohort_manifest_sha256']!r}
TEMPERATURE_SHA256={lock['temperature_sha256']!r}
REPO=Path('/tmp/math4995-g-development-source')
VENV=Path('/tmp/math4995-py311')
BASE=Path('/kaggle/working/math4995-g-development-v1')
ARCHIVE=Path('/kaggle/working/math4995-g-development-v1.zip')
AUDIT=Path('/kaggle/working/development-independent-audit.json')
RESUME_FROM=''
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
bundles=list(Path('/kaggle/input').rglob('math4995-g-development-source.bundle'))
inputs=list(Path('/kaggle/input').rglob('development-questions.jsonl'))
if len(bundles)!=1 or len(inputs)!=1:raise RuntimeError('Attach exactly one pinned private development input dataset')
DATA=inputs[0]
assert sha(bundles[0])==BUNDLE_SHA256 and sha(DATA)==DATA_SHA256
if not REPO.exists():
 subprocess.run(['git','clone','--no-checkout',str(bundles[0]),str(REPO)],check=True)
 subprocess.run(['git','-C',str(REPO),'checkout','--detach',SOURCE_REF],check=True)
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==SOURCE_REF
assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
assert sha(REPO/'capstone/phase3/cohort_manifest_v1.json')==COHORT_SHA256
assert sha(REPO/'capstone/phase31/evidence/frozen_temperatures_v1.json')==TEMPERATURE_SHA256
print('Pinned development-only source/data/temperature verified. No test input supplied.')
''')
    md('## Cell 2 — Reuse the validated isolated Python/Torch environment; GPU0 only\n')
    code(envcode)
    md('## Cell 3 — Optional captured checkpoint restore and failure archive helper\nRestore only an extracted compatible development-v1 root. Never attach test data or combine different runs.\n')
    code('''import shutil,zipfile

def compatible(path):
 try:
  identity=json.loads(path.read_text())['identity']
  return identity['role']=='G_DEVELOPMENT_ONLY_500' and identity['cohort_sha256']==COHORT_SHA256 and identity['data_sha256']==DATA_SHA256 and identity['temperature_sha256']==TEMPERATURE_SHA256
 except (OSError,ValueError,KeyError):return False
if not (BASE/'manifest.json').exists():
 candidates=sorted(p.parent for p in Path('/kaggle/input').rglob('manifest.json') if compatible(p))
 if RESUME_FROM:
  source=Path(RESUME_FROM)
  if not compatible(source/'manifest.json'):raise RuntimeError('Incompatible development checkpoint')
 elif len(candidates)>1:raise RuntimeError('Choose one RESUME_FROM root explicitly')
 else:source=candidates[0] if candidates else None
 if source is not None:
  if BASE.exists() and any(BASE.iterdir()):raise RuntimeError('Refusing checkpoint merge')
  if source.is_symlink() or any(p.is_symlink() for p in source.rglob('*')):raise RuntimeError('Symlink checkpoint')
  shutil.copytree(source,BASE,dirs_exist_ok=True)
  print('Restored captured checkpoint; exact identity/records checked by runner')
 else:BASE.mkdir(parents=True,exist_ok=True);print('Fresh development checkpoint')
else:print('Existing writable checkpoint; exact identity verification required')

def archive_run(complete):
 target=ARCHIVE if complete else ARCHIVE.with_name(ARCHIVE.stem+'-partial.zip')
 temp=target.with_suffix('.tmp')
 with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(BASE.rglob('*')):
   if p.is_file() and not p.is_symlink():z.write(p,Path(BASE.name)/p.relative_to(BASE))
  if AUDIT.exists():z.write(AUDIT,AUDIT.name)
 os.replace(temp,target)
 print({'complete':complete,'archive':target.name,'bytes':target.stat().st_size,'sha256':sha(target)})
 return target
''')
    md('## Cell 4 — Tokenizer-only preflight of every development question\n')
    code('''download="""
import json,sys
from pathlib import Path
from transformers import AutoTokenizer,AutoConfig
repo=Path(sys.argv[1]);cfg=json.loads((repo/'capstone/triviaqa_v2/protocol.json').read_text())
for cls in [AutoTokenizer,AutoConfig]:cls.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],cache_dir=str(repo/'.hf-cache'),trust_remote_code=False)
"""
subprocess.run([PYTHON,'-c',download,str(REPO)],env=RUN_ENV,check=True)
RUNNER=str(REPO/'capstone/extension_g/development.py')
subprocess.run([PYTHON,RUNNER,'preflight','--data',str(DATA),'--out',str(BASE)],env=RUN_ENV,check=True)
assert json.loads((BASE/'preflight.json').read_text())['status']=='DEVELOPMENT_TOKENIZER_ONLY_PASS'
''')
    md('## Cell 5 — Future authorized development GPU run\nRequires separate approval. This cell runs inference once and then separate CPU validation. No automatic retry, new fit or test reader. On ordinary failure it attempts to package existing evidence, including staging; this does not make staged records valid.\n')
    code('''command=[PYTHON,'-u',RUNNER,'run','--data',str(DATA),'--out',str(BASE),'--execute-development-gpu']
try:
 with (BASE/'inference.log').open('a') as log:
  process=subprocess.Popen(command,env=RUN_ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  for line in process.stdout:
   log.write(line);log.flush();print(line,end='',flush=True)
  result=process.wait()
 if result:raise RuntimeError('Development run stopped; preserve evidence and review; no automatic retry')
 subprocess.run([PYTHON,RUNNER,'audit','--data',str(DATA),'--out',str(BASE),'--audit-report',str(AUDIT)],env=RUN_ENV,check=True)
except BaseException:
 archive_run(False)
 raise
''')
    md('## Cell 6 — Completion and fixed-temperature checks (CPU)\n')
    code('''report=json.loads(AUDIT.read_text());status=json.loads((BASE/'execution_status.json').read_text())
assert report['status']=='DEVELOPMENT500_ARTIFACT_VALIDATION_PASS' and report['records']==500
assert report['temperature_sha256']==TEMPERATURE_SHA256 and not report['test_accessed']
assert status['status']=='DEVELOPMENT_COMPLETE_REVIEW_REQUIRED' and status['records']==500
assert len(list((BASE/'chunks').glob('*.zip')))==20
assert sha(REPO/'capstone/phase31/evidence/frozen_temperatures_v1.json')==TEMPERATURE_SHA256
print(json.dumps(report,indent=2))
''')
    md('## Cell 7 — Preserve complete output for independent download review\n')
    code('''from IPython.display import FileLink,display
archive_run(True)
display(FileLink(str(ARCHIVE)))
print('Download and independently review. No test access, AUROC tuning or further GPU job is authorized by this notebook.')
''')
    md('## Preservation and limits\nSave Version → Save & Run All captures /kaggle/working when output capture succeeds. Browser disconnect does not terminate a batch job; hard VM loss before capture can lose data. Ordinary failures attempt a partial ZIP; kill/power/disk failures may prevent it. Capture and download all outputs/logs before recovery. Restore an extracted captured development root plus the exact private source/data; identity and every committed query must pass before new inference. Complete checkpoints allocate no model. Staging, corrupt chunks or changed identities require CPU review. No resumed GPU run was exercised during preparation. Stop before test2000 and await the next approval.\n')
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'kaggle':{'accelerator':'gpu','isInternetEnabled':True,'isGpuEnabled':True,'sourceType':'notebook'}},'nbformat':4,'nbformat_minor':4}
    target=ROOT/'capstone/phase31/MATH4995_kaggle_development500_v1.ipynb';target.write_text(json.dumps(nb,indent=1)+'\n')
    for i,c in enumerate(cells):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    receipt.update(notebook_sha256=sha(target),compiled_code_cells=7,environment_cell_byte_identical_to_reference=True)
    (ROOT/'capstone/phase31/evidence/development_notebook_preparation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
