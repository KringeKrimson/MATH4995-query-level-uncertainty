# Experiments and reproduction

Start with the [repository quick start](../README.md#reproduce-the-work) for a checkout-only CPU check. The [results index](../results/README.md) leads to the frozen numerical tables and independent receipts for each contribution. Historical directory names identify the original protocols and receipts.

| Contribution | Method and executable entry point | Evidence and access |
|---|---|---|
| [Reproduction audit](#reproduction-audit) | Released arrays, suffix handling, cohort alignment and metric replay | Checkout includes a ten-matrix fixture and validation summary. Full published-score replay needs the pinned upstream arrays. |
| [Layer/token factorial ablation](#layertoken-factorial-ablation) | Cross final-only and weighted layers with final-only and weighted tokens | Frozen aggregate CSVs and forest plot. Computational replay needs both released arrays and protected capture inputs. |
| [Intermediate readout normalization](#intermediate-readout-normalization) | Paired R0/R2 study on independently reserved Phi and Qwen cohorts | Prospective comparisons and receipts. Fresh inference on the original cohorts needs protected inputs, model revisions and GPU access. |
| [Pairwise ranking analysis](#pairwise-ranking-analysis) | Decompose AUROC change into credits gained and lost | Retrospective, with full-IC, intermediate-only and shared-final controls. Replay uses protected scores. |
| [Mathematical score localization](#mathematical-score-localization) | Exact shared-row attenuation and a six-cell positive-sign certificate | Algebra and retrospectively verified application. Replay uses protected probabilities. |
| [Label sensitivity](#label-sensitivity) | Alternate lexical evaluators and exact label-perturbation envelopes | Retrospective. Replay uses protected labels, scores and witnesses. |
| [Threshold and decision stability](#threshold-and-decision-stability) | Development quantiles, transfer, matched coverage and interval uncertainty | Retrospective. Replay uses protected development and evaluation captures. |

## Reproduction audit

```sh
python capstone/replay_reference.py --n 10 --out outputs/reference_replay.json
```

Use the [CPU dependencies](../README.md#reproduce-the-work). The saved-matrix replay checks the original scoring path against independent aggregation. The [audit](../docs/REPOSITORY_AUDIT.md) and [release inventory](../capstone/phase5/AUDIT_AND_LITERATURE.md) describe the broader replay and mismatches. The [input gate](../capstone/portfolio_b/inputs.py) pins the original [released arrays](https://huggingface.co/datasets/Lihuchen/query-level-uncertainty), row alignment and reconstruction checks. An authorized replay uses the `validate` stage below, which also gates the protected captures. The [dual-mode GPU smoke receipt](../capstone/kaggle/GPU_SMOKE_REPORT_2026-10-23.md) records the current API and reference suffix checks.

## Layer/token factorial ablation

The [frozen specification](../capstone/portfolio_b/PORTFOLIO_B_IMPLEMENTATION_SPEC.md) defines P (corner), F (token-weighted final row), L (layer-weighted final column), and I (full weighted IC). The main comparison adds layers at fixed token weights, AUROC(I) − AUROC(F). The [analysis implementation](../capstone/portfolio_b/core.py) and [retrospective execution summary](../capstone/portfolio_b/evidence/EXECUTION_SUMMARY.md) document all four scores, the anomalous 250-query Phi–SciQ slice and the exact-string-cluster bootstrap for two released SciQ cohorts. The `factorial` stage follows `validate`.

## Intermediate readout normalization

- **Phi.** Use the [frozen protocol](../capstone/phase3/protocol_v1.json), [reference and development records](../capstone/phase31/README.md), [held-out methods](../capstone/phase33/METHODS_AND_PROVENANCE.md) and [executed recovery notebook](../capstone/phase33/MATH4995_kaggle_test2000_recovery_v1.1.ipynb).
- **Qwen.** Use the [frozen protocol](../capstone/phase4b/PROTOCOL_v1.0.md), [development guide](../capstone/phase4b/KAGGLE_GUIDE.md), [sealed test template](../capstone/phase4c/MATH4995_kaggle_qwen_test2000_sealed_PREPARED_v1.ipynb) and [execution and validation report](../capstone/phase4d/REPORT.md). The report records which launch flag was enabled in the actual sealed test.

Both 2,000-query tests used one T4, FP16, batch size one and greedy decoding with a 128-token cap. The pinned scientific readout uses float32 before float64 score aggregation. Original model/tokenizer revisions, seeds, environment pins, retention windows, labels and bootstraps are in the linked protocols. A checkout can rebuild the [primary results table](../report/README.md) from verified aggregates without an inference run. The [reproduction guide](../docs/REPRODUCIBILITY.md) describes the captured environment and access prerequisites.

## Pairwise ranking analysis

The `pairs` stage reports positive–negative pair-credit gains and losses with half credit for ties, all nine transitions, and changes invisible to AUROC within label classes. It reuses the fitted weighted readouts and the fixed canonical labels. [Implementation](../capstone/portfolio_b/core.py) · [Pair-credit results](../capstone/portfolio_b/evidence/pair_movement.csv)

## Mathematical score localization

The weighted score difference is the difference of the intermediate-only scores times the common nonfinal weight. The `localize` stage verifies that the six retained cells certify the sign on both captures, assuming independent replacement of omitted nonfinal probabilities in [0,1] and a shared final row. [Derivations and limits](../docs/FINAL_RESEARCH_FREEZE.md) · [Implementation](../capstone/portfolio_b/core.py) · [Certificates](../capstone/portfolio_b/evidence/localization.csv)

## Label sensitivity

The `labels` stage compares strict alias exact match and maximum-alias ROUGE-L with the primary lexical endpoint. It also computes exact attainable AUROC-difference extrema under pre-specified label-flip budgets, with the scores held fixed. These extrema describe a finite-cohort sensitivity analysis rather than estimates of the semantic error rate. [Implementation](../capstone/portfolio_b/label_sensitivity.py) · [Validation](../capstone/portfolio_b/evidence/label_validation.json)

## Threshold and decision stability

The [initial policy workflow](../docs/REPRODUCIBILITY.md#choose-the-required-level-of-evidence) rebuilds threshold transfer, accepted-set overlap and fixed-coverage risk from captured scores. The `thresholds` stage adds paired cutoff-estimation uncertainty across the three development coverage targets. The [integrated coverage identity](../docs/FINAL_RESEARCH_FREEZE.md#proposition-2--integrated-empirical-coverage-and-mean-score-shift) links mean score differences to acceptance differences across the unit threshold range. [Implementation](../capstone/portfolio_b/thresholds.py) · [Results](../capstone/portfolio_b/evidence/threshold_uncertainty.csv)

## Authorized replay of the archived analyses

The [source gate](../capstone/portfolio_b/inputs.py) expects the original MATH4995 workspace layout with the repository at `query_level_uncertainty/`, sibling `.audit/` evidence, the workspace specification, and protected capture files under the repository's ignored `outputs/`. The [execution receipt](../capstone/portfolio_b/evidence/execution_receipt.json) and [frozen specification](../capstone/portfolio_b/PORTFOLIO_B_IMPLEMENTATION_SPEC.md) document software versions and exact source requirements. Use the archive-era Git snapshot when verifying the original full source ledger against the original directory layout. With authorized access and the matching environment, this command describes the complete historical CPU replay in a fresh ignored run directory.

```sh
python -m capstone.portfolio_b.run \
  --workspace .. --out outputs/portfolio-b-replay --stage all --optional
```

For staged execution, use `validate`, `factorial`, `pairs`, `localize`, `labels`, `thresholds`, then `finish` with the same workspace and output path. A fresh checkout without protected captures can run the saved-array check and rebuild the plots from frozen aggregates. See the [reproduction guide](../docs/REPRODUCIBILITY.md) for what each level verifies.
