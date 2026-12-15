"""Run the unchanged Phase 1.5 script, retain context and checkpoint partial results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from support import checkpoint_zip, export_readout_context, snapshot_sources, write_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--tiny-validation', action='store_true', help='Cached random tiny CPU model, no pretrained inference.')
    args = parser.parse_args()
    # The tested pipeline already uses device_map='cuda:0'; expose only that GPU.
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '0'
    env['PYTHONUNBUFFERED'] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    args.base.mkdir(parents=True, exist_ok=True)
    snapshot_sources(ROOT, args.base)
    started = time.time()
    status = {'status': 'RUNNING', 'tiny_validation': args.tiny_validation,
              'pretrained_gpu_pass_claimed': False, 'started_unix': started,
              'study': '10 GSM8K questions, both modes; not Extension G',
              'device': 'cuda:0 only' if not args.tiny_validation else 'CPU tiny validation'}
    write_json(args.base/'execution_status.json', status)
    command = [sys.executable, str(ROOT/'capstone/run_dual_smoke.py'), '--out', str(args.base/'run')]
    if args.tiny_validation:
        command.append('--tiny-validation')
    failure = None
    process = None
    try:
        with (args.base/'inference.log').open('a') as log:
            process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
                if '; saved' in line:
                    # Storage-only checkpoint after each completed mode; no score changes.
                    checkpoint_zip(args.base, args.archive)
            returncode = process.wait()
        if returncode:
            raise RuntimeError(f'Inference process exited {returncode}; inspect inference.log and resume checkpoint.')
        status['status'] = 'CPU_PIPELINE_PASS_ONLY' if args.tiny_validation else 'INFERENCE_COMPLETE_ANALYSIS_PENDING'
    except BaseException as error:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        failure = error
        status.update(status='INCOMPLETE', error=str(error))
    finally:
        cfg = json.loads((ROOT/'capstone/config.json').read_text())
        if not args.tiny_validation:
            snapshot = ROOT/'.hf-cache'/('models--'+cfg['model_name'].replace('/','--'))/'snapshots'/cfg['model_revision']
            try:
                context = export_readout_context(snapshot, args.base/'provenance/readout_context', cfg['model_revision'])
                status['readout_context_saved'] = context['weights_sha256']
            except (OSError, ValueError, KeyError) as error:
                status['readout_context_error'] = str(error)
                if failure is None:
                    failure = RuntimeError('Readout provenance export failed; scores remain available. '+str(error))
                    status['status'] = 'PROVENANCE_INCOMPLETE'
        status['elapsed_seconds'] = time.time()-started
        write_json(args.base/'execution_status.json', status)
        result = checkpoint_zip(args.base, args.archive)
        print('Checkpoint written:', result['archive'], flush=True)
    if failure is not None:
        raise failure


if __name__ == '__main__':
    main()
