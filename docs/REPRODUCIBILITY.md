# Reproduction and recovery

Python 3.11 and torch 2.6.0 were used for the CPU workflows. Install the [reproduction dependencies](../tests/requirements-reproduction.txt) using the [quick start](../README.md#reproduce-the-work). For report-only work, use the smaller [report environment](../report/README.md). Historical inference pins and inputs are part of the [notebook records](../notebooks/README.md).

## Checkout-only CPU checks

From the repository root, with the CPU environment activated:

```sh
PYTHONPATH=src python -m ic_research.reproduction --n 10 --out outputs/reference_replay.json
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py'
```

The saved-matrix replay compares the original upstream aggregation with an independent calculation over ten bundled GSM8K/Phi examples. Synthetic checks cover the factorial, pair transitions, ties, exact relabeling, localization and threshold behavior. These commands do not need pretrained weights. Use the [report build](../report/README.md) to regenerate plots and tables from tracked aggregates.

## Replay Portfolio B with authorized inputs

The [runner](../src/ic_research/retrospective/run.py) and its six analysis modules retain their archived bytes. The [frozen receipt](../results/retrospective/execution_receipt.json) pins the old source layout and cohort/capture hashes. The local workspace used for the original runs contains sibling `.audit/` evidence and four capture directories under `query_level_uncertainty/outputs/`. A regular checkout includes the numeric results and immutable receipts. Record-level replay requires authorized access to those original inputs.

From the reorganized repository root, set `reference_workspace` to the parent of the original `query_level_uncertainty/` checkout and `replay_workspace` to a **new** scratch path outside the repository. Use the Python 3.11 environment with the packages in the execution receipt.

```sh
source_checkout="$PWD"
research_python="$(command -v python)"
reference_workspace="/path/to/original/MATH4995"
replay_workspace="/path/to/new/replay-workspace"

"$research_python" archive/restore_workspace.py "$replay_workspace" --portfolio-inputs "$reference_workspace"
(
  cd "$replay_workspace/query_level_uncertainty"
  export PYTHONPATH="$source_checkout/src:$PWD"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3
  export MPLCONFIGDIR="$replay_workspace/mpl"
  "$research_python" -m ic_research.retrospective.run \
    --workspace .. --out outputs/structural-replay --stage all --optional
)
```

The recovery tool checks out `4e3a2e5`, the source commit in the execution receipt. It places only links to the original input directories inside the private scratch workspace and keeps generated outputs separate. The stage gate rechecks the input hashes before consuming them. Use a fresh replay directory every time. Keep the replay's `private/` contents outside Git. To step through the same pipeline, use `validate`, `factorial`, `pairs`, `localize`, `labels`, `thresholds`, then `finish` with the same workspace and output path.

Compare the completed aggregate CSV and figure hashes with the [independent replay receipt](../results/retrospective/reproducibility_check.json). Timing, workspace/runtime metadata and container hashes are recorded separately.

## Restore an original workflow

For the initial policy scripts, historical GPU notebooks or any command written against `capstone/`, use the [archival recovery instructions](../archive/README.md). For example, after restoring the old layout and making its authorized local inputs available, the original policy commands are:

```sh
python capstone/phase5/analyze.py --out outputs/phase5-replay
python capstone/phase5/validate.py --analysis outputs/phase5-replay
python capstone/phase5/plot.py --analysis outputs/phase5-replay --out outputs/phase5-replay/figures
```

The [policy receipt](../results/threshold-stability/summary.json) lists the frozen inputs. The prior notebooks require matching source bundles, model revisions and permitted cohort access. Recovery of the old source layout is separate from authentication or model execution.
