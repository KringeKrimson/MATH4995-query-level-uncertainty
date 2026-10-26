"""Prepare a disabled encrypted test notebook only after local development audit PASS."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def prepare(local_summary):
    summary=json.loads(local_summary.read_text())
    assert summary['independent_audit']['records']==100
    assert summary['independent_audit']['status']=='QWEN_DEVELOPMENT100_INDEPENDENT_ARTIFACT_AUDIT_PASS'
    assert summary['independent_audit']['resource_gate']['pass_gate']
    lock=ROOT/'capstone/phase4b/analysis_lock_v1.json'
    assert hashlib.sha256(lock.read_bytes()).hexdigest()=='38415af7fe32a76a61807e79702096cfe8cb2f04700dc17d77b94e4bc98d4826'
    original=json.loads((ROOT/'capstone/phase4b/MATH4995_kaggle_qwen_development100_v1.ipynb').read_text())
    code=[''.join(c['source']) for c in original['cells'] if c['cell_type']=='code']
    assert len(code)==6
    code[0]=code[0].replace('AUTHORIZED_DEVELOPMENT100','AUTHORIZED_TEST2000').replace('authorize Qwen development100','authorize Qwen test2000')
    code[0]=code[0].replace("DATA_SHA256='5f7af8ea1385f57d5ebc58c9bdcabcbd72cda9744d58eadb9c1f4b178fe59a31'", "DATA_SHA256='4d0d1794dd3c513e1f7b740ca323d944c2f63c2ba7a6da29e66afdca0b2ad899'\nDEVELOPMENT_DATA_SHA256='5f7af8ea1385f57d5ebc58c9bdcabcbd72cda9744d58eadb9c1f4b178fe59a31'")
    code[0]=code[0].replace("BASE=Path('/kaggle/working/math4995-qwen-development100-v1')", "BASE=Path('/kaggle/working/math4995-qwen-test2000-sealed-v1')")
    code[0]=code[0].replace("ARCHIVE=Path('/kaggle/working/math4995-qwen-development100-v1.zip')", "ARCHIVE=Path('/kaggle/working/math4995-qwen-test2000-sealed-v1.zip')")
    code[0]=code[0].replace("data=list(Path('/kaggle/input').rglob('qwen-development100.jsonl'))", "data=list(Path('/kaggle/input').rglob('qwen-test2000.jsonl'))\ndevelopment_data=list(Path('/kaggle/input').rglob('qwen-development100.jsonl'))\nif len(development_data)!=1:raise RuntimeError('Attach the exact audited development input')\nDEVELOPMENT_DATA=development_data[0]\nassert sha(DEVELOPMENT_DATA)==DEVELOPMENT_DATA_SHA256")
    code[0]=code[0].replace("raise RuntimeError('Attach exactly one private prepared dev100 input dataset')", "raise RuntimeError('Attach one pinned source bundle and reserved test input')")
    code[0]=code[0].replace("print('Pinned private dev100 source/input verified. No test input or private key supplied.')", """development_captures=[]
for p in Path('/kaggle/input').rglob('manifest.json'):
 try:
  identity=json.loads(p.read_text())['identity']
  if identity['scope']=='QWEN_R0R2_v1' and identity['partition']=='development' and identity['data_sha256']==DEVELOPMENT_DATA_SHA256 and identity['analysis_lock_sha256']==LOCK_SHA256:development_captures.append(p.parent)
 except (OSError,ValueError,KeyError):pass
if len(development_captures)!=1:raise RuntimeError('Attach exactly one complete audited development capture')
DEVELOPMENT_OUTPUT=development_captures[0]
print('Pinned source/data verified. Development is independently replayed before any test model allocation. No private key supplied.')""")
    # Identical pinned dependency/bootstrap cell; scientific source remains40a3c9b.
    code[2]=code[2].replace("'--data',str(DATA)", "'--data',str(DEVELOPMENT_DATA)")
    code[3]=code[3].replace("identity['partition']=='development'", "identity['partition']=='sealed_test'")
    code[4]=code[4].replace('qwen-development100-archive-receipt.json','qwen-test2000-archive-receipt.json')
    code[4]=code[4].replace("'--execute-development-gpu'", "'--partition','sealed_test','--development-output',str(DEVELOPMENT_OUTPUT),'--development-data',str(DEVELOPMENT_DATA),'--execute-test-gpu'")
    code[5]="""AUDIT=Path('/kaggle/working/qwen-test2000-public-integrity.json')
subprocess.run([PYTHON,str(RUNNER),'audit','--partition','sealed_test','--data',str(DATA),'--out',str(BASE),'--audit-report',str(AUDIT)],env=RUN_ENV,check=True)
report=json.loads(AUDIT.read_text())
assert report['status']=='QWEN_TEST2000_PUBLIC_INTEGRITY_PASS_PENDING_AUTHORIZED_UNSEAL'
assert report['records']==2000 and report['chunks']==80 and not report['test_outcomes_decrypted']
assert report['analysis_lock_sha256']==LOCK_SHA256
package()
print('Sealed capture complete. Download native outputs; independent integrity audit must precede separately authorized unsealing. No test metrics are computed here.')
"""
    titles=['Disabled prospective test2000 — separate authorization required',
            'Identical pinned environment; one visible T4',
            'Public metadata and exposed development token plans only',
            'Exact-identity sealed checkpoint recovery; no merging',
            'Future authorized encrypted test capture — no unseal/analysis',
            'Public integrity audit only; outcome lock remains sealed']
    descriptions=['Attach the original private source/development input, the independently audited development100 output, and the separately authorized reserved test input. Never attach a private key. Save & Run All only. The flag remains False.',
                  'Unchanged Python3.11.13/Torch2.6.0cu124/Transformers4.49.0. CUDA_VISIBLE_DEVICES=0. No automatic submission.',
                  'The runner independently audits all100 development records before loading a model. Frozen test token plans are checked by the existing runner before model allocation.',
                  'Attach at most one compatible extracted sealed capture. Completed encrypted records are hash/binding checked and skipped; a complete capture uses zero model allocations. Recovery needs separate authorization and original runtime/source.',
                  'Existing frozen runner only: R0/R2, greedy128,37×6, native FP16 diagnostics, one shared answer/cache. Each record is validated before authenticated encryption;25 records per chunk. Hard reserved-memory<13GiB and session≤4h gates. Finally package after ordinary exceptions. A hard VM loss can still destroy uncaptured files.',
                  'Require2000 records/80 chunks and source/model/lock/checkpoint integrity. No test outcomes, metrics or partial outcomes are inspected. Transfer and integrity verification precede any separate unseal approval.']
    cells=[]
    for title,description,source in zip(titles,descriptions,code):
        cells.append(dict(cell_type='markdown',metadata={},source=('## '+title+'\n'+description+'\n').splitlines(True)))
        compile(source,title,'exec')
        cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.splitlines(True)))
    target=HERE/'MATH4995_kaggle_qwen_test2000_sealed_PREPARED_v1.ipynb'
    notebook=dict(original,cells=cells)
    target.write_text(json.dumps(notebook,indent=1)+'\n')
    result=dict(status='QWEN_TEST2000_DISABLED_NOTEBOOK_PREPARED_CPU_PASS',notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                source_commit='40a3c9b35aec125aaf325cdee7c4a17950399269',analysis_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest(),
                development_audit_pass=True,test_model_inference=False,test_outcomes_accessed=False,launch_flag=False,
                cells_compiled=6,uploaded=False,submitted=False)
    (HERE/'evidence').mkdir(exist_ok=True)
    (HERE/'evidence/test_notebook_preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-summary',type=Path,required=True)
    prepare(p.parse_args().local_summary)
