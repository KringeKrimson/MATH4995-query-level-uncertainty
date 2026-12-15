"""Prepare local private dev100 inputs/notebook from a committed scientific source lock."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from capstone.phase4b import adapter as a


def main():
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip():raise ValueError('Commit validated source before preparing bundle')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    private=ROOT/'outputs/qwen-development100-input-v1';private.mkdir(parents=True,exist_ok=True);private.chmod(0o700)
    bundle=private/'math4995-qwen-development100-source.bundle'
    if bundle.exists():raise ValueError('Never overwrite pinned prepared source bundle')
    subprocess.run(['git','bundle','create',str(bundle),'HEAD'],cwd=ROOT,check=True)
    shutil.copyfile(ROOT/'outputs/qwen-cohort-v1/development/questions.jsonl',private/'qwen-development100.jsonl')
    for p in private.iterdir():p.chmod(0o600)
    manifest=json.loads((a.HERE/'cohort_manifest_v1.json').read_text())
    receipt=dict(source_commit=commit,bundle_sha256=a.sha(bundle),bundle_bytes=bundle.stat().st_size,
        data_sha256=manifest['partitions']['development']['sha256'],cohort_sha256=a.sha(a.HERE/'cohort_manifest_v1.json'),
        analysis_lock_sha256=a.sha(a.HERE/'analysis_lock_v1.json'),queries=100,test_payload_included=False,
        private_key_included=False,model_weights_included=False,uploaded_to_Kaggle=False,GPU_executed=False)
    assert a.sha(private/'qwen-development100.jsonl')==receipt['data_sha256']
    cells=[]
    def md(x):cells.append(dict(cell_type='markdown',metadata={},source=x.splitlines(True)))
    def code(x):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=x.splitlines(True)))
    md('# MATH4995 — prospective Qwen development100 v1\nPREPARED ONLY. No pretrained execution is currently authorized. After separate approval, enable the explicit launch switch below and use private Save Version → Save & Run All with Internet and T4 x2; the process exposes GPU0 only. Exactly100 development queries, no test payload, no new cohort/setting selection.\n')
    code(f'''from pathlib import Path
import hashlib,json,os,subprocess,sys,zipfile
AUTHORIZED_DEVELOPMENT100=False  # Change only after a separate explicit pretrained-run authorization.
if not AUTHORIZED_DEVELOPMENT100:
 raise RuntimeError('Prepared only: separately authorize Qwen development100 before launching this notebook.')
if os.environ.get('KAGGLE_KERNEL_RUN_TYPE')!='Batch':
 raise RuntimeError('Use Save Version → Save & Run All; no interactive pretrained run.')
SOURCE_COMMIT={commit!r}
BUNDLE_SHA256={receipt['bundle_sha256']!r}
DATA_SHA256={receipt['data_sha256']!r}
LOCK_SHA256={receipt['analysis_lock_sha256']!r}
REPO=Path('/tmp/math4995-qwen-source')
VENV=Path('/tmp/math4995-qwen-python311')
BASE=Path('/kaggle/working/math4995-qwen-development100-v1')
ARCHIVE=Path('/kaggle/working/math4995-qwen-development100-v1.zip')
RESUME_FROM=''  # Optional captured output folder from precisely this locked experiment.
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
bundles=list(Path('/kaggle/input').rglob('math4995-qwen-development100-source.bundle'))
data=list(Path('/kaggle/input').rglob('qwen-development100.jsonl'))
if len(bundles)!=1 or len(data)!=1:raise RuntimeError('Attach exactly one private prepared dev100 input dataset')
BUNDLE=bundles[0];DATA=data[0]
assert sha(BUNDLE)==BUNDLE_SHA256 and sha(DATA)==DATA_SHA256
if not REPO.exists():
 subprocess.run(['git','clone','--no-checkout',str(BUNDLE),str(REPO)],check=True)
 subprocess.run(['git','-C',str(REPO),'checkout','--detach',SOURCE_COMMIT],check=True)
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==SOURCE_COMMIT
assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain'],text=True).strip()
assert sha(REPO/'capstone/phase4b/analysis_lock_v1.json')==LOCK_SHA256
print('Pinned private dev100 source/input verified. No test input or private key supplied.')
''')
    md('## Isolated pinned environment\nNo pretrained model is allocated in this cell.\n')
    code('''subprocess.run([sys.executable,'-m','pip','install','uv==0.9.26'],check=True)
bootstrap=os.environ.copy();bootstrap['UV_PYTHON_INSTALL_DIR']='/tmp/math4995-qwen-uv-python'
if not (VENV/'bin/python').exists():
 subprocess.run([sys.executable,'-m','uv','venv','--python','3.11.13','--managed-python','--seed',str(VENV)],env=bootstrap,check=True)
PYTHON=str(VENV/'bin/python')
subprocess.run([PYTHON,'-m','pip','install','torch==2.6.0','--index-url','https://download.pytorch.org/whl/cu124'],check=True)
subprocess.run([PYTHON,'-m','pip','install','-r',str(REPO/'capstone/triviaqa_v2/requirements.txt'),'cryptography==50.0.2'],check=True)
RUN_ENV=os.environ.copy();RUN_ENV.update(CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
check="""
import platform,torch,transformers,numpy
assert platform.python_version()=='3.11.13'
assert torch.__version__=='2.6.0+cu124' and transformers.__version__=='4.49.0' and numpy.__version__=='1.26.4'
assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'T4' in p.name and p.total_memory>=14*2**30
print('Pinned environment, one visible T4; no model loaded.')
"""
subprocess.run([PYTHON,'-c',check],env=RUN_ENV,check=True)
''')
    md('## Download pinned PUBLIC tokenizer/config only; verify all100 frozen plans\n')
    code('''download="""
import json,sys
from pathlib import Path
from huggingface_hub import snapshot_download
repo=Path(sys.argv[1]);cfg=json.loads((repo/'capstone/phase4b/protocol_v1.json').read_text())
snapshot_download(cfg['model']['id'],revision=cfg['model']['model_revision'],token=False,
 local_dir=str(repo/'outputs/qwen-metadata'),allow_patterns=list(cfg['model']['metadata_sha256']))
"""
subprocess.run([PYTHON,'-c',download,str(REPO)],env=RUN_ENV,check=True)
META=REPO/'outputs/qwen-metadata';RUNNER=REPO/'capstone/phase4b/workflow.py'
BASE.mkdir(parents=True,exist_ok=True)
subprocess.run([PYTHON,str(RUNNER),'preflight','--data',str(DATA),'--out',str(BASE),'--tokenizer-metadata',str(META)],env=RUN_ENV,check=True)
''')
    md('## Optional exact-identity checkpoint restore\nCaptured checkpoints can be attached as private input. No merging, no regeneration of completed answers.\n')
    code('''import shutil
def compatible(folder):
 try:
  identity=json.loads((folder/'manifest.json').read_text())['identity']
  return identity['scope']=='QWEN_R0R2_v1' and identity['partition']=='development' and identity['data_sha256']==DATA_SHA256 and identity['analysis_lock_sha256']==LOCK_SHA256
 except (OSError,ValueError,KeyError):return False
if not (BASE/'manifest.json').exists():
 candidates=[p.parent for p in Path('/kaggle/input').rglob('manifest.json') if compatible(p.parent)]
 if RESUME_FROM:
  source=Path(RESUME_FROM)
  if not compatible(source):raise RuntimeError('Incompatible checkpoint')
 elif len(candidates)>1:raise RuntimeError('Choose one checkpoint explicitly; never merge')
 else:source=candidates[0] if candidates else None
 if source is not None:
  if any(p.name!='preflight.json' for p in BASE.iterdir()):raise RuntimeError('Refusing to merge output folders')
  if any(p.is_symlink() for p in source.rglob('*')):raise RuntimeError('Symlink checkpoint')
  shutil.copytree(source,BASE,dirs_exist_ok=True)
  print('Restored checkpoint; every completed record is audited before continuation.')
''')
    md('## Separately authorized pretrained development100, once\nOne model load per incomplete session; first10 audit before query11, fixed128 generation, R0/R2 from one shared state cache, atomic records/chunks25. Finally archive available outputs even on an ordinary Python failure. No automatic second submission.\n')
    code('''def package():
 if not BASE.exists():return
 tmp=ARCHIVE.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as archive:
  for p in sorted(BASE.rglob('*')):
   if p.is_symlink():raise RuntimeError('Symlink capture')
   if p.is_file() and not p.name.endswith('.tmp'):archive.write(p,Path(BASE.name)/p.relative_to(BASE))
 os.replace(tmp,ARCHIVE)
 receipt={'archive_bytes':ARCHIVE.stat().st_size,'archive_sha256':sha(ARCHIVE),'analysis_lock_sha256':LOCK_SHA256}
 (ARCHIVE.parent/'qwen-development100-archive-receipt.json').write_text(json.dumps(receipt,indent=2)+'\\n')
 print(receipt)
command=[PYTHON,'-u',str(RUNNER),'run','--data',str(DATA),'--out',str(BASE),'--tokenizer-metadata',str(META),'--execute-development-gpu']
try:
 with (BASE/'inference.log').open('a') as log:
  proc=subprocess.Popen(command,env=RUN_ENV,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
  status=proc.wait()
 if status:raise RuntimeError('Stopped: preserve checkpoints/logs and review; no automatic retry or protocol change.')
finally:package()
''')
    md('## Independent CPU replay and exploratory development diagnostics\n')
    code('''AUDIT=Path('/kaggle/working/qwen-development100-independent-audit.json')
subprocess.run([PYTHON,str(RUNNER),'audit','--data',str(DATA),'--out',str(BASE),'--audit-report',str(AUDIT)],env=RUN_ENV,check=True)
report=json.loads(AUDIT.read_text())
assert report['status']=='QWEN_DEVELOPMENT100_INDEPENDENT_ARTIFACT_AUDIT_PASS' and report['records']==100
assert report['resource_gate']['pass_gate']
ANALYSIS=Path('/kaggle/working/qwen-development100-analysis')
subprocess.run([PYTHON,str(REPO/'capstone/phase4b/analyze_development.py'),'--capture',str(BASE),'--data',str(DATA),'--out',str(ANALYSIS)],env=RUN_ENV,check=True)
package()
print('Completed100 development queries. Download native outputs, archive receipt, audit and analysis for local review. Test2000 remains separately unauthorized.')
''')
    md('## Persistence\nA saved batch continues after a browser disconnect. Save Version outputs preserve /kaggle/working after capture; a hard VM loss can destroy files not yet captured by Kaggle. Atomic query directories and chunks bound recovery work but cannot guarantee recovery from total VM loss. Failed saved-version outputs may be incomplete: verify archive SHA, members, lock and every record before resuming. Attach one captured output folder with the same source/input and retain this notebook identity. Complete checkpoints allocate no model. Staging/corruption or a changed runtime/model requires review. No private key, test payload or pretrained weights belongs in the attached source dataset.\n')
    notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python3',language='python',name='python3'),language_info=dict(name='python'),kaggle=dict(accelerator='gpu',isInternetEnabled=True,isGpuEnabled=True,sourceType='notebook')),nbformat=4,nbformat_minor=4)
    target=a.HERE/'MATH4995_kaggle_qwen_development100_v1.ipynb'
    target.write_text(json.dumps(notebook,indent=1)+'\n')
    for i,c in enumerate(cells):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    receipt.update(status='QWEN_DEV100_NOTEBOOK_PREPARED_CPU_COMPILE_PASS',notebook_sha256=a.sha(target),code_cells=sum(c['cell_type']=='code' for c in cells),launch_switch=False)
    a.write_json(a.HERE/'evidence/notebook_preparation.json',receipt);a.write_json(private/'input_receipt.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
