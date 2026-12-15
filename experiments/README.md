# Experiments

The [results index](../results/README.md) lists the evidence and independent checks for every contribution. [Reproduction and recovery](../docs/REPRODUCIBILITY.md) explains the CPU environment, protected inputs and frozen execution paths.

| Contribution | Implementation and method | Evidence |
|---|---|---|
| Reproduction audit | [Saved-matrix replay](../src/ic_research/reproduction.py), [release audit](../docs/REPOSITORY_AUDIT.md) and [dual-mode smoke report](reproduction/GPU_SMOKE_REPORT.md) | [Ten-matrix receipt](../results/reproduction/reference_replay_n10.json) and [source gates](../results/retrospective/validation.json) |
| Aggregation ablation | [Shared factorial implementation](../src/ic_research/retrospective/core.py), stage `factorial`. Adds layers while fixing token weights. | [Factorial contrasts](../results/retrospective/factorial_contrasts.csv) |
| Readout normalization | [Phi and Qwen experiment protocols](normalization/README.md) and [CPU readout package](../src/ic_research/normalization/) | [Frozen prospective effects](../results/normalization/study_comparison.csv) |
| Pairwise ranking | [Pair credit in the common runner](../src/ic_research/retrospective/core.py), stage `pairs`. Accounts for corrected and spoiled orderings, including half-credit ties. | [Pair movement](../results/retrospective/pair_movement.csv) |
| Score localization | [Bounded nonfinal-cell perturbations](../src/ic_research/retrospective/core.py), stage `localize`. Checks the six-cell sign certificate under fixed shared-final scores. | [Localization certificates](../results/retrospective/localization.csv) |
| Label sensitivity | [Exact extrema under fixed scores](../src/ic_research/retrospective/label_sensitivity.py), stage `labels`. Separates lexical-evaluator comparisons from adversarial label flips. | [Exact envelopes](../results/retrospective/label_sensitivity.csv) |
| Threshold stability | [Policy findings](threshold-stability/findings.md) and [paired cutoff resampling](../src/ic_research/retrospective/thresholds.py), stage `thresholds`. | [Cutoff uncertainty](../results/retrospective/threshold_uncertainty.csv) and [matched coverage](../results/threshold-stability/fixed_coverage.csv) |

The [frozen Portfolio B specification](retrospective/PORTFOLIO_B_IMPLEMENTATION_SPEC.md) covers the aggregation, ranking, localization, label and threshold stages. They share source gates, score arrays and validation, so the [runner](../src/ic_research/retrospective/run.py) exposes them as stages of one pipeline. This layout preserves the original implementation without duplicating code or data. The retrospective results do not replace the independently reserved, prospective normalization tests.

For the checkout-only replay, follow the [CPU quick start](../README.md#reproduce-the-work). An authorized Portfolio B replay uses the [restored workspace](../docs/REPRODUCIBILITY.md#replay-portfolio-b-with-authorized-inputs). The original capture recipes and their upstream revisions are linked in [Notebooks](../notebooks/README.md).
