"""Generate the uploadable Kaggle notebook with an immutable source commit."""
import argparse
import json
from pathlib import Path
import re


def build(source_ref):
    if not re.fullmatch(r'[0-9a-f]{40}', source_ref):
        raise ValueError('A full immutable Git commit is required.')
    cells = []

    def md(source):
        cells.append({'cell_type':'markdown','metadata':{},'source':source.splitlines(True)})

    def code(source):
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                      'source':source.splitlines(True)})

    md('''# MATH4995 — Kaggle dual-mode smoke test
Primary platform: **Kaggle**. The original Colab notebook remains a fallback.

This notebook executes **exactly 10 GSM8K questions × 2 modes**, one shared Phi-3 model loaded on **one T4**. It does not run the full dataset, Phi–TriviaQA reproduction, or Extension G. `PAPER_REFERENCE_BEHAVIOR` reconstructs the stored token-position behavior; the historical system prompt remains unknown.

Before execution: keep this notebook private; select **Settings → Accelerator → GPU T4 ×2** if that is the available T4 option, and **Internet → On**. Only device 0 is exposed to the inference process; the second GPU's memory is not pooled or used. Add **Add-ons → Secrets → GH_TOKEN** (fine-grained GitHub token with Contents read access to the private capstone repo), and enable it for this notebook.

Recommended first execution: **Save Version → Save & Run All** after configuring Secrets/settings. This starts a fresh session; do not first run all cells interactively and then accidentally pay for a second fresh run. Alternatively run cells 1–7 interactively and use Quick Save with output files enabled, then verify the saved version actually contains the archive.

All outputs go to `/kaggle/working/math4995/`, with a downloadable `/kaggle/working/math4995-checkpoint.zip`. An unsaved working directory is not durable storage. See `KAGGLE_GUIDE.md` for recovery and exact UI steps. No cell has been executed in this delivered notebook.
''')
    md('## Cell 1 — Paths, pinned private GitHub checkout and optional resume path')
    code('''from pathlib import Path
import base64, json, os, subprocess, sys, time
from kaggle_secrets import UserSecretsClient

SOURCE_REF = '''+repr(source_ref)+'''
URL = 'https://github.com/KringeKrimson/MATH4995-query-level-uncertainty.git'
REPO = Path('/tmp/MATH4995-query-level-uncertainty')
VENV = Path('/tmp/math4995-venv')
BASE = Path('/kaggle/working/math4995')
ARCHIVE = Path('/kaggle/working/math4995-checkpoint.zip')
# First run: leave blank. If one prior output is attached, its run folder is auto-detected.
# If more than one is attached, enter the full /kaggle/input/.../math4995/run path here.
RESUME_FROM = ''
BASE.mkdir(parents=True, exist_ok=True)
REPO.parent.mkdir(parents=True, exist_ok=True)

if REPO.exists():
    actual = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'], text=True).strip()
    if actual != SOURCE_REF:
        raise RuntimeError('Existing temporary checkout has a different revision. Start a fresh session or use a new REPO folder.')
else:
    try:
        token = UserSecretsClient().get_secret('GH_TOKEN')
    except Exception:
        raise RuntimeError('Add-ons → Secrets: create GH_TOKEN and enable it for this notebook.') from None
    auth = base64.b64encode(('x-access-token:'+token).encode()).decode()
    git_env = os.environ.copy()
    git_env.update(GIT_TERMINAL_PROMPT='0', GIT_CONFIG_COUNT='1',
                   GIT_CONFIG_KEY_0='http.https://github.com/.extraheader',
                   GIT_CONFIG_VALUE_0='Authorization: Basic '+auth,
                   GIT_TRACE='0', GIT_CURL_VERBOSE='0', GIT_TRACE_CURL='0')
    try:
        for command in [
            ['git','clone','--no-checkout',URL,str(REPO)],
            ['git','-C',str(REPO),'fetch','origin',SOURCE_REF],
            ['git','-C',str(REPO),'checkout','--detach',SOURCE_REF]]:
            result = subprocess.run(command, env=git_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if result.returncode:
                raise RuntimeError('Private checkout failed. Check Internet, GH_TOKEN expiry, and Contents read access. If a partial checkout remains, use a fresh session/new REPO path.')
    finally:
        del token, auth, git_env
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip() == SOURCE_REF
print('Pinned source:', SOURCE_REF)
# Secrets are never placed in URLs, source files, git config files, or artifact archives.
''')
    md('## Cell 2 — Isolated pinned dependencies and one-T4 preflight (no inference)')
    code('''if not (3,10) <= sys.version_info[:2] <= (3,12):
    raise RuntimeError('These pins require Python 3.10–3.12. Select a compatible Kaggle environment or use the unchanged Colab fallback; report this before changing dependencies.')
if not (VENV/'bin/python').exists():
    subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(VENV)],check=True)
PYTHON = str(VENV/'bin/python')
subprocess.run([PYTHON,'-m','pip','install','--upgrade','-r',
                str(REPO/'capstone/kaggle/requirements-kaggle.txt')],check=True)
RUN_ENV = os.environ.copy()
RUN_ENV['CUDA_VISIBLE_DEVICES'] = '0'
RUN_ENV['PYTHONUNBUFFERED'] = '1'
preflight = """
import json, torch, transformers
from packaging.version import Version
from transformers.models.phi3.modeling_phi3 import Phi3ForCausalLM
assert Version(torch.__version__.split('+')[0]) >= Version('2.3.0'), 'CUDA PyTorch >=2.3 is required.'
assert torch.cuda.is_available(), 'Select a T4 accelerator in Settings.'
assert torch.cuda.device_count() == 1, 'Exactly one device must be visible.'
p=torch.cuda.get_device_properties(0)
assert 'T4' in p.name, 'This notebook targets T4; choose GPU T4 in Kaggle Settings.'
assert p.total_memory >= 14*2**30, 'Insufficient single-device VRAM.'
assert transformers.__version__ == '4.49.0'
print(json.dumps({'torch':torch.__version__,'transformers':transformers.__version__,
 'visible_devices':torch.cuda.device_count(),'gpu':p.name,'vram_gib':p.total_memory/2**30,
 'cuda_runtime':torch.version.cuda},indent=2))
"""
subprocess.run([PYTHON,'-c',preflight],env=RUN_ENV,check=True)
''')
    md('## Cell 3 — Restore an attached checkpoint and retain source/research provenance')
    code('''sys.path.insert(0,str(REPO/'capstone/kaggle'))
from support import restore_checkpoint
print(restore_checkpoint(BASE,Path('/kaggle/input'),RESUME_FROM))
# The runner refuses changed source/config/library versions; do not edit manifests to bypass that check.
''')
    md('## Cell 4 — CPU tokenizer-only audit and saved-reference replay')
    code('''preflight = """
import json,sys
from pathlib import Path
from transformers import AutoTokenizer,AutoConfig
repo=Path(sys.argv[1]);cfg=json.loads((repo/'capstone/config.json').read_text())
for cls in [AutoTokenizer,AutoConfig]:
 cls.from_pretrained(cfg['model_name'],revision=cfg['model_revision'],
                     cache_dir=str(repo/'.hf-cache'),trust_remote_code=False)
"""
subprocess.run([PYTHON,'-c',preflight,str(REPO)],env=RUN_ENV,check=True)
subprocess.run([PYTHON,str(REPO/'capstone/modes.py'),'--out',str(BASE/'mode_audit.json')],env=RUN_ENV,check=True)
subprocess.run([PYTHON,str(REPO/'capstone/replay_reference.py'),'--n','10',
                '--out',str(BASE/'reference_replay_n10.json')],env=RUN_ENV,check=True)
''')
    md('## Cell 5 — Both modes, one shared Phi-3 load (only pretrained inference cell)')
    code('''subprocess.run([PYTHON,str(REPO/'capstone/kaggle/run_kaggle.py'),
                '--base',str(BASE),'--archive',str(ARCHIVE)],env=RUN_ENV,check=True)
# On an ordinary process error, the wrapper saves a partial archive before raising.
# A hard VM loss can still destroy files that Kaggle has not saved.
''')
    md('## Cell 6 — CPU comparison and heatmaps')
    code('''subprocess.run([PYTHON,str(REPO/'capstone/analyze_dual.py'),
                '--run',str(BASE/'run'),'--out',str(BASE/'analysis')],env=RUN_ENV,check=True)
''')
    md('## Cell 7 — Inspect verdict, finalize archive and download')
    code('''from support import checkpoint_zip,write_json
from IPython.display import HTML,FileLink,display
verdict = json.loads((BASE/'analysis/diagnostics.json').read_text())
execution = json.loads((BASE/'execution_status.json').read_text())
if verdict['status'] != 'GPU_SMOKE_PASS' or not execution.get('readout_context_saved'):
    checkpoint_zip(BASE,ARCHIVE)
    raise RuntimeError('Smoke or provenance checks incomplete; inspect diagnostics and saved checkpoint.')
execution['status']='GPU_SMOKE_PASS'
execution['pretrained_gpu_pass_claimed']=True
write_json(BASE/'execution_status.json',execution)
print(json.dumps(verdict,indent=2))
print(checkpoint_zip(BASE,ARCHIVE))
display(HTML((BASE/'analysis/analysis.html').read_text()))
display(FileLink(str(ARCHIVE)))
print('After the saved version completes, use Output to download math4995-checkpoint.zip.')
print('Keep this 10-question debugging cohort separate from future held-out Phi–TriviaQA work.')
''')
    md('''## Persistence, interruption and scope
**Save & Run All starts a fresh session.** It does not inherit unsaved interactive files. Use it once as the initial GPU run, or attach a prior saved checkpoint before launching a later saved run. Download the checkpoint when available. For recovery in a new session, attach the prior notebook output (or an unzipped checkpoint uploaded as a private Kaggle Dataset) via Add Input. Cell 3 finds one dual-mode run and copies it from read-only `/kaggle/input` into writable `/kaggle/working`. Cells 5–7 then validate checksums, skip completed mode runs, and rebuild reports. If nothing survived the old session, the ten-question run must restart. Files-only persistence, if available, is best-effort convenience, not a durable checkpoint guarantee.

PASS needs ten pairs / twenty mode runs, 33 hidden-state entries, selected matrices 33×2 and 33×3, all original checks, and saved compact model provenance. Score differences between modes are expected. `PAPER_REFERENCE_BEHAVIOR` is a token-position reconstruction, not verified historical-prompt reproduction.

The later research direction remains G (R0/R1/R2/R3), fallback D, secondary E, as defined October 14. No normalization variants, threshold calibration, AUROC reproduction or full-dataset inference are run here.
''')
    for i,cell in enumerate(cells):
        cell['id'] = f'kaggle-phase15-{i:02d}'
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
            'language_info':{'name':'python'},'math4995':{'source_ref':source_ref,'prepared_only':True}},
            'nbformat':4,'nbformat_minor':5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-ref', required=True)
    args = parser.parse_args()
    notebook = build(args.source_ref)
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), '<kaggle cell>', 'exec')
    target = Path(__file__).parent/'MATH4995_kaggle_dual_smoke.ipynb'
    target.write_text(json.dumps(notebook, indent=2)+'\n')
    print(target)


if __name__ == '__main__':
    main()
