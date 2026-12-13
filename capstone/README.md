# Capstone development chronology

The [experiment index](../experiments/README.md) organizes the finished work by scientific contribution. This chronological index preserves the original identifiers for frozen protocols, implementations, receipts and aggregate results.

| Stage | Evidence |
|---|---|
| Upstream replay and dual-mode GSM8K | [Ten-query verified GPU smoke test](kaggle/GPU_SMOKE_REPORT_2026-10-23.md), [saved-array replay](replay_reference.py), [Colab fallback](colab/MATH4995_phase1_smoke.ipynb) |
| Phi–TriviaQA debugging | [Pilot20](triviaqa/PILOT_REPORT_2026-10-23.md), [revised evaluator and debug32](phase22/REPORT_v2.0.md) |
| Phi independent normalization study | [Reservation and freeze](phase3/README.md), [reference500](phase31/README.md), [development500](phase32/REPORT.md), [held-out test2000](phase33/REPORT.md) |
| Phi mechanism and independent Qwen validation | [Post-hoc Phi analysis](phase4a/MECHANISTIC_FINDINGS.md), [Qwen protocol](phase4b/PROTOCOL_v1.0.md), [Qwen held-out test2000](phase4d/REPORT.md) |
| October decision stability and calibration | [Post-hoc threshold and matched-coverage analysis](phase5/EXPLORATORY_FINDINGS.md), [analysis entry points](phase5/README.md) |
| December Portfolio B retrospective analysis | [Frozen specification](portfolio_b/PORTFOLIO_B_IMPLEMENTATION_SPEC.md), [aggregate tables, vector figures and receipts](portfolio_b/evidence/), [final archive and findings](../docs/FINAL_RESEARCH_FREEZE.md) |

Earlier planning documents retain their original status and dates. The actual execution reports establish which jobs completed and which checks passed. Published-score replay is distinct from inference on new reservations, and the held-out primary tests are distinct from the later policy study.

The phase-specific reports are the historical record. The [claim-to-evidence matrix](../docs/CLAIM_EVIDENCE_MATRIX.md) is the consolidated index for the final report. Use the [reproduction guide](../docs/REPRODUCIBILITY.md) to choose between public-input checks, the aggregate-only report, and controlled reruns requiring private captures.
