"""Validate Kaggle orchestration with cached tiny CPU fixtures only."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from support import checkpoint_zip, export_readout_context, restore_checkpoint, sha
from build_notebook import build

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    checks = {}

    def run(arguments, fail=False):
        result = subprocess.run([sys.executable]+arguments, cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if (result.returncode == 0) == fail:
            raise RuntimeError(result.stdout)
        return result.stdout

    first = args.out/'first'/'math4995'
    archive = args.out/'first'/'math4995-checkpoint.zip'
    log = run(['capstone/kaggle/run_kaggle.py','--tiny-validation','--base',str(first),'--archive',str(archive)])
    (args.out/'first_run.log').write_text(log)
    run(['capstone/analyze_dual.py','--run',str(first/'run'),'--out',str(first/'analysis')])
    checks['twenty_tiny_cpu_mode_runs'] = json.loads((first/'run/summary.json').read_text())['completed_mode_runs'] == 20
    checks['not_a_pretrained_gpu_pass'] = json.loads((first/'analysis/diagnostics.json').read_text())['status'] == 'CPU_PIPELINE_PASS_ONLY'
    checks['one_model_allocation'] = json.loads((first/'run/manifest.json').read_text())['sessions'][-1]['model_allocations'] == 1
    baseline = ROOT/'outputs/phase15-final-tiny'
    if baseline.exists():
        checks['same_scores_as_prior_phase15'] = all(
            json.loads((first/'run'/mode/f'sample_{i:03d}.json').read_text())['ic'] ==
            json.loads((baseline/mode/f'sample_{i:03d}.json').read_text())['ic']
            for i in range(10) for mode in ['CURRENT_CODE_BEHAVIOR','PAPER_REFERENCE_BEHAVIOR'])

    log = run(['capstone/kaggle/run_kaggle.py','--tiny-validation','--base',str(first),'--archive',str(archive)])
    checks['complete_rerun_skips_all_inference'] = 'IC=' not in log and len(json.loads((first/'run/manifest.json').read_text())['sessions']) == 1
    input_root = args.out/'attached_input'
    source = input_root/'previous-notebook'/'math4995'
    shutil.copytree(first, source, dirs_exist_ok=True)
    for suffix in ['.json','.pt']:
        (source/'run/PAPER_REFERENCE_BEHAVIOR'/('sample_003'+suffix)).unlink()
    restored = args.out/'restored'/'math4995'
    restore_checkpoint(restored, input_root)
    kept = restored/'run/CURRENT_CODE_BEHAVIOR/sample_003.pt'
    before = sha(kept)
    log = run(['capstone/kaggle/run_kaggle.py','--tiny-validation','--base',str(restored),
               '--archive',str(args.out/'restored/checkpoint.zip')])
    checks['attached_input_restores_and_recomputes_only_one_mode'] = log.count('IC=') == 1 and '003 PAPER_REFERENCE_BEHAVIOR:' in log and sha(kept) == before
    run(['capstone/analyze_dual.py','--run',str(restored/'run'),'--out',str(restored/'analysis')])
    checks['resumed_scores_match_uninterrupted'] = (restored/'analysis/comparison.csv').read_bytes() == (first/'analysis/comparison.csv').read_bytes()
    copy2 = input_root/'another-notebook'/'math4995'
    shutil.copytree(first, copy2, dirs_exist_ok=True)
    try:
        restore_checkpoint(args.out/'ambiguous'/'math4995', input_root)
    except ValueError:
        checks['ambiguous_input_requires_explicit_choice'] = True
    else:
        raise RuntimeError('Ambiguous attached inputs accepted')

    failed = args.out/'failure'/'math4995'
    shutil.copytree(first, failed, dirs_exist_ok=True)
    manifest = json.loads((failed/'run/manifest.json').read_text())
    manifest['identity']['n'] = 9
    (failed/'run/manifest.json').write_text(json.dumps(manifest))
    failed_archive = args.out/'failure/checkpoint.zip'
    run(['capstone/kaggle/run_kaggle.py','--tiny-validation','--base',str(failed),
         '--archive',str(failed_archive)], fail=True)
    checks['failure_preserves_archive_without_gpu_pass'] = failed_archive.exists() and json.loads((failed/'execution_status.json').read_text())['status'] == 'INCOMPLETE'
    with zipfile.ZipFile(failed_archive) as z:
        checks['archive_excludes_checkout_cache_and_credentials'] = all(
            not any(x in {'.git','.hf-cache','.venv'} for x in Path(name).parts) for name in z.namelist())
    checks['failed_manifest_mismatch_does_not_trigger_inference'] = 'IC=' not in (failed/'inference.log').read_text().split('Configuration/source/version mismatch')[-1]

    # Small random safetensors shards, not pretrained weights or normalization experiments.
    import torch
    from safetensors.torch import save_file, load_file
    fixture = args.out/'synthetic_snapshot'
    fixture.mkdir(exist_ok=True)
    torch.manual_seed(5)
    head, norm = torch.randn(4000,32), torch.randn(32)
    save_file({'lm_head.weight':head}, str(fixture/'head.safetensors'))
    save_file({'model.norm.weight':norm}, str(fixture/'norm.safetensors'))
    (fixture/'config.json').write_text(json.dumps({'hidden_size':32,'num_hidden_layers':2,'rms_norm_eps':1e-5}))
    (fixture/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{
        'lm_head.weight':'head.safetensors','model.norm.weight':'norm.safetensors'}}))
    context = args.out/'synthetic_context'
    meta = export_readout_context(fixture, context, 'synthetic-offline-fixture')
    weights = load_file(context/'weights.safetensors')
    checks['compact_context_preserves_exact_rows_norm_and_dtype_casts'] = bool(
        torch.equal(weights['yes_no_head_rows_stored'],head[[3869,1939]]) and
        torch.equal(weights['final_rmsnorm_weight_stored'],norm) and
        torch.equal(weights['yes_no_head_rows_fp16'],head[[3869,1939]].half()) and
        meta['rms_norm_eps'] == 1e-5 and not meta['scientific_readout_computed'])
    # Reuse compact context even if the disposable source/model cache is gone.
    checks['context_reusable_without_model_cache'] = export_readout_context(args.out/'missing_cache',context,
                                                                         'synthetic-offline-fixture') == meta
    try:
        export_readout_context(fixture,context,'wrong-revision')
    except ValueError:
        checks['different_context_revision_rejected'] = True
    else:
        raise RuntimeError('Wrong context revision accepted')

    notebook = build('2659a012d04b6c94b64d5de34e1f62346c92df1c')
    code_cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    for cell in code_cells:
        compile(''.join(cell['source']),'<kaggle cell>','exec')
    checks['seven_notebook_code_cells_compile'] = len(code_cells) == 7
    checks['only_cell5_calls_gpu_wrapper'] = [i+1 for i,c in enumerate(code_cells)
                     if 'run_kaggle.py' in ''.join(c['source'])] == [5]
    checks['one_gpu_visibility_pinned'] = "RUN_ENV['CUDA_VISIBLE_DEVICES'] = '0'" in ''.join(code_cells[1]['source'])
    for file in (ROOT/'capstone/kaggle').glob('*.py'):
        ast.parse(file.read_text())
    original_paths = list((ROOT/'ql_uncertainty').glob('*.py'))+list((ROOT/'eval_ql_uncertainty').glob('*.py'))
    checks['authors_source_unchanged'] = all(p.read_bytes() == subprocess.check_output(
        ['git','-C',str(ROOT),'show','fd97b88:'+str(p.relative_to(ROOT))]) for p in original_paths)
    stable = ['capstone/run_dual_smoke.py','capstone/contracts.py','capstone/modes.py','capstone/smoke.py',
              'capstone/analyze_dual.py','capstone/config.json','capstone/colab/MATH4995_phase1_smoke.ipynb']
    checks['tested_pipeline_config_and_colab_byte_identical'] = all((ROOT/p).read_bytes() == subprocess.check_output(
        ['git','-C',str(ROOT),'show','2659a01:'+p]) for p in stable)
    report = {'status':'CPU_PREPARATION_PASS' if all(checks.values()) else 'FAIL',
              'pretrained_inference_executed':False,'kaggle_job_launched':False,
              'extension_G_implemented':False,'checks':checks}
    (ROOT/'capstone/checks/kaggle_offline_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not all(checks.values()):
        raise RuntimeError('One or more offline checks failed')


if __name__ == '__main__':
    main()
