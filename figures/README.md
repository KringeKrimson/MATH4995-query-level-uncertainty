# Publication figures

These GitHub previews are rendered from the vector figures used in the [research report](../report/MATH4995-final-report.pdf). All four use frozen aggregate evidence. The archived exploratory figures remain with their original [checksums](../capstone/portfolio_b/evidence/reproducibility_check.json).

| Figure | Preview | Canonical input |
|---|---|---|
| Matched factorial ablation | [Forest plots](factorial.png) | [Factorial contrasts](../capstone/portfolio_b/evidence/factorial_contrasts.csv) |
| Pairwise ranking analysis | [Gain, loss and net pair credit](pair-movement.png) | [Pair movement](../capstone/portfolio_b/evidence/pair_movement.csv) |
| Label sensitivity | [Exact finite-cohort envelopes](label-sensitivity.png) | [Label sensitivity](../capstone/portfolio_b/evidence/label_sensitivity.csv) |
| Threshold and decision stability | [Fixed and re-estimated cutoff intervals](threshold-uncertainty.png) | [Threshold uncertainty](../capstone/portfolio_b/evidence/threshold_uncertainty.csv) |

For editable vector PDFs, install the [report dependencies](../report/requirements.txt) and run `python report/publication_figures.py` from the repository root. This writes to `report/build/generated/publication/`. The [renderer](../report/publication_figures.py) and [Matplotlib style](../report/publication.mplstyle) are the same ones used by the report build. The report captions give the estimands, units and uncertainty definitions.
