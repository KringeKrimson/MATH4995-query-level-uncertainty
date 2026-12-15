"""CPU entry point and integrity receipt for the frozen Portfolio B specification."""
import argparse
from datetime import datetime
import importlib.metadata
import os
from pathlib import Path
import platform
import re
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

from . import core, inputs, label_sensitivity, thresholds
from .statistics import BATCH, DRAWS, SEED, benchmark, require, synthetic_checks

STAGES = {
    'validate': ('validation.json', None),
    'factorial': ('factorial_validation.json', 'validation.json'),
    'pairs': ('pair_validation.json', 'factorial_validation.json'),
    'localize': ('localization_validation.json', 'pair_validation.json'),
    'labels': ('label_validation.json', 'localization_validation.json'),
    'thresholds': ('threshold_validation.json', 'label_validation.json'),
}


def verify_outputs(out, complete):
    counts = {}
    expected = {'factorial_scores.csv': 52, 'factorial_contrasts.csv': 84, 'pair_transitions.csv': 54,
                'pair_movement.csv': 6, 'localization.csv': 2, 'cell_contributions.csv': 14}
    for name, count in expected.items():
        rows = inputs.read_csv(out / name)
        require(rows and all(r['tier'] in (inputs.RELEASE_TIER, inputs.CAPTURE_TIER) for r in rows),
                f'Empty or unlabeled output: {name}')
        if complete:
            require(len(rows) == count, f'Incomplete output table: {name}')
        counts[name] = len(rows)
    scores = inputs.read_csv(out / 'factorial_scores.csv')
    effects = inputs.read_csv(out / 'factorial_contrasts.csv')
    for cohort, readout in {(r['cohort'], r['readout']) for r in scores}:
        require({r['cell'] for r in scores if (r['cohort'], r['readout']) == (cohort, readout)} == set('PFLI'),
                'A reported factorial cohort is missing a score')
        require({r['contrast'] for r in effects if (r['cohort'], r['readout']) == (cohort, readout)} == set(core.CONTRASTS),
                'A reported factorial cohort is missing a required contrast')
    return counts


def verify_figures(out):
    from PIL import Image
    from .figures import render

    checks = {}
    for name in render(out):
        path = out / name
        if path.suffix == '.png':
            with Image.open(path) as figure:
                width, height = figure.size
                figure.verify()
            require(width > 1000 and height > 600, f'Unexpected figure dimensions: {name}')
            checks[name] = [width, height]
        else:
            pdf = path.read_bytes()
            require(pdf.startswith(b'%PDF-') and len(re.findall(rb'/Type\s*/Page\b', pdf)) == 1,
                    f'Invalid single-page figure: {name}')
            checks[name] = 'single-page PDF'
    return checks


def finish(workspace, repo, out):
    started = perf_counter()
    stages = {name: inputs.load_json(out / f)['status'] if (out / f).exists() else 'not run'
              for name, (f, _) in STAGES.items()}
    essential = ('validate', 'factorial', 'pairs', 'localize')
    require(all(stages[name] in ('pass', 'partial', 'blocked') for name in essential), 'Essential stages not all addressed')
    complete = all(stages[name] == 'pass' for name in essential)
    counts = verify_outputs(out, complete)
    ledger_path = out / 'private/source_integrity.json'
    ledger = inputs.load_json(ledger_path)
    changed = [path for path, digest in ledger.items() if not (workspace / path).is_file() or
               inputs.sha(workspace / path) != digest]
    require(not changed, f'Integrity verification found {len(changed)} changed frozen inputs')
    figures = verify_figures(out)
    packages = {n: importlib.metadata.version(n) for n in ('numpy', 'torch', 'matplotlib', 'rouge-score', 'pillow')}
    sources = {p.name: inputs.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    outputs = [p for p in out.iterdir() if p.suffix in ('.csv', '.json', '.md') and p.name != 'execution_receipt.json']
    outputs.extend(out / name for name in figures)
    now = datetime.now(ZoneInfo('Asia/Hong_Kong'))
    inputs.write_json(out / 'execution_receipt.json', dict(
        status='pass' if complete else 'partial', finalized_hong_kong=now.isoformat(timespec='seconds'),
        execution_scope='CPU-only analysis of frozen released and capstone captures',
        exploratory=True, gpu_inference=False, fresh_common_cohort=False,
        stage_status=stages, expected_output_rows_verified=counts, figures=figures,
        workspace_git_revision=inputs.git(repo, 'rev-parse', 'HEAD'), code_sha256=sources,
        specification_sha256=inputs.sha(workspace / 'PORTFOLIO_B_IMPLEMENTATION_SPEC.md'),
        immutable_files_verified=len(ledger), changed_immutable_files=0, source_ledger_sha256=inputs.sha(ledger_path),
        result_sha256={str(path.relative_to(out)): inputs.sha(path) for path in sorted(outputs)},
        software={'python': platform.python_version(), 'packages': packages, 'system': platform.platform(),
                  'blas': np.show_config(mode='dicts')['Build Dependencies']['blas'],
                  'openblas_num_threads': os.environ.get('OPENBLAS_NUM_THREADS')},
        resampling={'rng': 'PCG64', 'draws': DRAWS, 'paired_seed': SEED, 'auc_batch': BATCH,
                    'threshold_development_seed': thresholds.DEVELOPMENT_SEED,
                    'threshold_evaluation_seed': thresholds.EVALUATION_SEED,
                    'interval': 'pointwise percentile, np.quantile linear'},
        final_verification_seconds=perf_counter() - started,
        public_results_omit_question_level_inputs=True))
    print(f'Finalized {out}: {len(ledger)} frozen files verified and {len(figures)} figure files checked', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True, help='MATH4995 workspace containing the spec and audit')
    parser.add_argument('--out', type=Path, required=True, help='Run directory under the capstone repository outputs/')
    parser.add_argument('--stage', choices=('all', *STAGES, 'finish'), default='all')
    parser.add_argument('--optional', action='store_true', help='Run both optional CPU stages with --stage all')
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    repo = workspace / 'query_level_uncertainty'
    out = args.out.resolve()
    require(out.parent == (repo / 'outputs').resolve(), 'Use a new top-level ignored output run directory')
    os.umask(0o077)
    if args.stage in ('all', 'validate'):
        out.mkdir(mode=0o700, exist_ok=False)
        (out / 'private').mkdir(mode=0o700)
    if args.stage == 'all':
        names = ['validate', 'factorial', 'pairs', 'localize']
        if args.optional:
            names.extend(('labels', 'thresholds'))
        names.append('finish')
    else:
        names = [args.stage]
    operations = dict(factorial=core.factorial, pairs=core.pair_decomposition, localize=core.localization,
                      labels=label_sensitivity.label_sensitivity, thresholds=thresholds.threshold_uncertainty)
    for name in names:
        try:
            if name == 'validate':
                inputs.write_json(out / 'synthetic_benchmark.json', dict(status='pass', synthetic=synthetic_checks(),
                                                                        benchmark=benchmark()))
                inputs.validate(workspace, repo, out)
            elif name == 'finish':
                finish(workspace, repo, out)
            else:
                stamp, depends_on = STAGES[name]
                require((out / depends_on).is_file(), f'Run prior stage first: {depends_on}')
                require(not (out / stamp).exists(), f'Stage output already exists: {stamp}')
                operations[name](repo, out)
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            if out.is_dir():
                inputs.write_json(out / f'{name}_blocked.json', dict(status='blocked', error_type=type(exc).__name__,
                                                                     message=str(exc)))
            raise


if __name__ == '__main__':
    main()
