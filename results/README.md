# Results and verification

The tables below link to canonical tracked aggregates. The protocol and cohort membership for each result are described in [Experiments](../experiments/README.md). See the [research freeze](../docs/FINAL_RESEARCH_FREEZE.md) for which findings are prospective, predeclared descriptive, mathematical or retrospective.

| Contribution | Aggregate or report | Verification |
|---|---|---|
| Reproduction audit | [Published-score and code audit](../docs/REPOSITORY_AUDIT.md) | [Ten-query replay receipt](../capstone/checks/reference_replay_n10.json), [release and capture source gates](../capstone/portfolio_b/evidence/validation.json) |
| Layer/token factorial ablation | [Four score cells](../capstone/portfolio_b/evidence/factorial_scores.csv), [paired contrasts](../capstone/portfolio_b/evidence/factorial_contrasts.csv) | [Factorial validation](../capstone/portfolio_b/evidence/factorial_validation.json) |
| Intermediate readout normalization | [Held-out primary effects, intervals and descriptive diagnostics](../capstone/phase4d/evidence/study_comparison.csv) | [Phi](../capstone/phase33/evidence/final_package_validation.json), [Qwen](../capstone/phase4d/evidence/final_validation.json) |
| Pairwise ranking analysis | [Gross and net pair credit](../capstone/portfolio_b/evidence/pair_movement.csv), [transition counts](../capstone/portfolio_b/evidence/pair_transitions.csv) | [Pair validation](../capstone/portfolio_b/evidence/pair_validation.json) |
| Mathematical score localization | [Six-cell sign certificate](../capstone/portfolio_b/evidence/localization.csv), [cell contributions](../capstone/portfolio_b/evidence/cell_contributions.csv) | [Localization validation](../capstone/portfolio_b/evidence/localization_validation.json) |
| Label sensitivity | [Exact extrema](../capstone/portfolio_b/evidence/label_sensitivity.csv), [alternative evaluators](../capstone/portfolio_b/evidence/label_alternatives.csv), [budget milestones](../capstone/portfolio_b/evidence/label_sensitivity_milestones.csv) | [Label validation](../capstone/portfolio_b/evidence/label_validation.json) |
| Threshold and decision stability | [Transfer policies](../capstone/phase5/evidence/threshold_transfer.csv), [cutoff uncertainty](../capstone/portfolio_b/evidence/threshold_uncertainty.csv), [matched coverage](../capstone/phase5/evidence/fixed_coverage.csv) | [Policy validation](../capstone/phase5/evidence/independent_validation.json), [two-sample bootstrap validation](../capstone/portfolio_b/evidence/threshold_validation.json) |

The [December retrospective execution receipt](../capstone/portfolio_b/evidence/execution_receipt.json) records input and output checksums and interval settings. Its [independent replay receipt](../capstone/portfolio_b/evidence/reproducibility_check.json) pins the 12 aggregate tables and 12 archived figure files. Claims and exact evidence locations are listed in the [claim-to-evidence matrix](../docs/CLAIM_EVIDENCE_MATRIX.md). Publication renderings are indexed in [Figures](../figures/README.md).

Checkout-only verification uses aggregates and small fixtures. A per-query replay requires separately authorized access to the original protected records. The tracked historical archive includes additional fixtures subject to the [data and permissions review](../docs/PROVENANCE.md).
