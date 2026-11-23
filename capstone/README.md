# Capstone experiments

Start with the [project findings](../README.md) and [reproduction guide](../docs/REPRODUCIBILITY.md). The subdirectories record frozen protocols, implementation, receipts and aggregate results in chronological phases.

| Stage | Evidence |
|---|---|
| Upstream replay and dual-mode GSM8K | [Ten-query verified GPU smoke test](kaggle/GPU_SMOKE_REPORT_2026-10-23.md), [saved-array replay](replay_reference.py), [Colab fallback](colab/MATH4995_phase1_smoke.ipynb) |
| Phi–TriviaQA debugging | [Pilot20](triviaqa/PILOT_REPORT_2026-10-23.md), [revised evaluator and debug32](phase22/REPORT_v2.0.md) |
| Phi independent normalization study | [Reservation and freeze](phase3/README.md), [reference500](phase31/README.md), [development500](phase32/REPORT.md), [held-out test2000](phase33/REPORT.md) |
| Phi mechanism and independent Qwen validation | [Post-hoc Phi analysis](phase4a/MECHANISTIC_FINDINGS.md), [Qwen protocol](phase4b/PROTOCOL_v1.0.md), [Qwen held-out test2000](phase4d/REPORT.md) |
| Decision stability | [Post-hoc threshold and matched-coverage analysis](phase5/EXPLORATORY_FINDINGS.md), [analysis entry points](phase5/README.md) |

Earlier planning documents retain their original status and dates. The actual execution reports establish which jobs completed and which checks passed. Published-score replay is distinct from inference on new reservations, and the held-out primary tests are distinct from the later policy study.
