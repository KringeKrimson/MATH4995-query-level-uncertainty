# Capstone development chronology

The [experiment index](../experiments/README.md) organizes the finished work by scientific contribution. This chronological index preserves the original identifiers for frozen protocols, implementations, receipts and aggregate results.

| Stage | Evidence |
|---|---|
| Upstream replay and dual-mode GSM8K | [Ten-query verified GPU smoke test](../experiments/reproduction/GPU_SMOKE_REPORT.md), [saved-array replay](../src/ic_research/reproduction.py), [Colab fallback](../notebooks/reproduction/MATH4995_phase1_smoke.ipynb) |
| Phi–TriviaQA debugging | [Pilot20](pilots/first-triviaqa/PILOT_REPORT_2026-10-23.md), [revised evaluator and debug32](pilots/feasibility/REPORT_v2.0.md) |
| Phi independent normalization study | [Reservation and freeze](normalization/phi/reference/README.md), [reference500](normalization/phi/development/README.md), [development500](normalization/phi/sealed-test-preparation/REPORT.md), [held-out test2000](../experiments/normalization/phi/held-out-report.md) |
| Phi mechanism and independent Qwen validation | [Post-hoc Phi analysis](normalization/mechanistic-followup/MECHANISTIC_FINDINGS.md), [Qwen protocol](../experiments/normalization/qwen/methods.md), [Qwen held-out test2000](../experiments/normalization/qwen/held-out-report.md) |
| October decision stability and calibration | [Post-hoc threshold and matched-coverage analysis](../experiments/threshold-stability/findings.md), [analysis entry points](threshold-stability/README.md) |
| December Portfolio B retrospective analysis | [Frozen specification](../experiments/retrospective/PORTFOLIO_B_IMPLEMENTATION_SPEC.md), [aggregate tables, vector figures and receipts](../results/retrospective/), [final archive and findings](../docs/FINAL_RESEARCH_FREEZE.md) |

Earlier planning documents retain their original status and dates. The actual execution reports establish which jobs completed and which checks passed. Published-score replay is distinct from inference on new reservations, and the held-out primary tests are distinct from the later policy study.

The phase-specific reports are the historical record. The [claim-to-evidence matrix](../docs/CLAIM_EVIDENCE_MATRIX.md) is the consolidated index for the final report. Use the [reproduction guide](../docs/REPRODUCIBILITY.md) to choose between public-input checks, the aggregate-only report, and controlled reruns requiring private captures.
