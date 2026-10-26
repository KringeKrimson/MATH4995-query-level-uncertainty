# Phase 4B — prepared Qwen validation

**Preparation complete; no pretrained inference authorized or executed.**

- [Decision report, risks and next milestone](REPORT.md)
- [Final protocol v1.0 and licensing](PROTOCOL_v1.0.md)
- [100/2,000 reservation and zero-intersection checks](RESERVATION.md)
- [Frozen statistical/source lock](analysis_lock_v1.json)
- [CPU validation evidence](evidence/cpu_validation.json)
- [Prepared private Kaggle development100 notebook](MATH4995_kaggle_qwen_development100_v1.ipynb)
- [Execution and checkpoint-recovery guide](KAGGLE_GUIDE.md)

GO for a **separately authorized** Qwen development100 saved batch. The notebook's launch switch remainsFalse. No source/data upload, pretrained allocation, test launch or unseal has occurred. The completed Phi and Phase4A work remain unchanged.

The first future GPU milestone is100 development queries, first10 independently checked before query11, with one shared R0/R2 cache. Native37-entry/FP16/final-norm/head checks, reserved VRAM<13GiB, measured test-runtime projection≤4hours, whole-answer lexical evaluation and all frozen numerical tolerances must pass. Low accuracy/AUROC is not a failure or reason to change settings. Test2000 needs a later independent authorization and uses encrypted outcomes bound to the already frozen analysis lock.

Local protected inputs: `outputs/qwen-cohort-v1/`. Local prepared development payload: `outputs/qwen-development100-input-v1/`. Neither is committed. No GitHub Secret is needed because the notebook uses a pinned private source bundle; Qwen is public/ungated under its research license. No manual action is required to finish this CPU preparation.

## CPU replay only

The full CPU suite uses public fixtures, a tiny **random** CPU model, synthetic selected-state tensors and tokenizer-only reserved-input checks. It never loads pretrained weights or test model outcomes:

```bash
.venv/bin/python capstone/phase4b/validate_cpu.py
.venv/bin/python capstone/phase4b/workflow.py preflight --data outputs/qwen-cohort-v1/development/questions.jsonl --out outputs/phase4b-development-preflight
```

Reservation is one-time and refuses replacement. `freeze.py` refuses altered lock content. Source/metadata/checkpoint mismatches require review, not an overwritten cohort, changed scientific setting or automatic GPU retry.
