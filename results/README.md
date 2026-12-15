# Results and verification

The tables below link to canonical tracked aggregates. The protocol and cohort membership for each result are described in [Experiments](../experiments/README.md). See the [research freeze](../docs/FINAL_RESEARCH_FREEZE.md) for which findings are prospective, predeclared descriptive, mathematical or retrospective.

| Contribution | Aggregate or report | Verification |
|---|---|---|
| Reproduction audit | [Published-score and code audit](../docs/REPOSITORY_AUDIT.md) | [Ten-query replay receipt](reproduction/reference_replay_n10.json), [release and capture source gates](retrospective/validation.json) |
| Layer/token factorial ablation | [Four score cells](retrospective/factorial_scores.csv), [paired contrasts](retrospective/factorial_contrasts.csv) | [Factorial validation](retrospective/factorial_validation.json) |
| Intermediate readout normalization | [Held-out primary effects, intervals and descriptive diagnostics](normalization/study_comparison.csv) | [Phi](normalization/phi/final_package_validation.json), [Qwen](normalization/qwen/final_validation.json) |
| Pairwise ranking analysis | [Gross and net pair credit](retrospective/pair_movement.csv), [transition counts](retrospective/pair_transitions.csv) | [Pair validation](retrospective/pair_validation.json) |
| Mathematical score localization | [Six-cell sign certificate](retrospective/localization.csv), [cell contributions](retrospective/cell_contributions.csv) | [Localization validation](retrospective/localization_validation.json) |
| Label sensitivity | [Exact extrema](retrospective/label_sensitivity.csv), [alternative evaluators](retrospective/label_alternatives.csv), [budget milestones](retrospective/label_sensitivity_milestones.csv) | [Label validation](retrospective/label_validation.json) |
| Threshold and decision stability | [Transfer policies](threshold-stability/threshold_transfer.csv), [cutoff uncertainty](retrospective/threshold_uncertainty.csv), [matched coverage](threshold-stability/fixed_coverage.csv) | [Policy validation](threshold-stability/independent_validation.json), [two-sample bootstrap validation](retrospective/threshold_validation.json) |

The [December retrospective execution receipt](retrospective/execution_receipt.json) records input and output checksums and interval settings. Its [independent replay receipt](retrospective/reproducibility_check.json) pins the 12 aggregate tables and 12 archived figure files. Claims and exact evidence locations are listed in the [claim-to-evidence matrix](../docs/CLAIM_EVIDENCE_MATRIX.md). Publication renderings are indexed in [Figures](../figures/README.md).

Checkout-only verification uses aggregates and small fixtures. A per-query replay requires separately authorized access to the original protected records. The tracked historical archive includes additional fixtures subject to the [data and permissions review](../docs/PROVENANCE.md).
