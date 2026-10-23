# Phase 2.1 — evaluation audit and protocol-freeze proposal

24 October 2026. **CPU audit completed. Larger reproduction: NO-GO pending approval and clean-pool verification.** No new GPU inference, future cohort reservation, pilot modification or Extension G implementation.

- [Evaluation disagreements, full-case evidence links and generation-limit analysis](EVALUATION_AUDIT_v0.1.md)
- [Protocol-freeze proposal v0.1 and three approval decisions](PROTOCOL_FREEZE_PROPOSAL_v0.1.md)
- [Dataset reservation and leakage-control plan](DATASET_RESERVATION_PLAN_v0.1.md)
- [Exact proposed templates/configuration (non-executable)](proposal_v0.1.json)
- [Full six-case source records and automatic labels](evidence/cases.json)
- [Separate unblinded qualitative judgments](qualitative_review_v0.1.json)
- [Reproducible CPU checks and exposure inventory](evidence/cpu_validation.json)

Key findings: four evaluator disagreements concern three sufficient entity answers and one ambiguous year target; two 64-token limit hits have different causes. These are qualitative observations, not new semantic labels. Validation has only **1,355** unique questions left after exact exclusions, so the 3,000-query target requires an explicitly approved source change.

Recommended decisions: primary reconstructed canonical ROUGE-L F1 >0.3 plus fixed supplementary evaluators; unchanged prompts with a 128-token generation cap for new runs; prospective train-source reservation after all debugging and author exclusions. The October 14 R0–R3 definitions, 500/500/2,000 split, shared states/labels and unchanged final returned state remain intact. The next proposed GPU milestone is **32 fresh debugging questions**, roughly **5–10 minutes on one T4** (allow 15), and requires separate authorization. No test set has been selected or examined.

To reproduce the CPU-only evidence, use the existing environment with `rouge-score==0.1.2`, `pyarrow==19.0.1` and the cached pinned tokenizer. Historical author downloads in the parent `.audit/evidence`, repository author records and the downloaded pilot directory are required. The frozen 64-file exposure inventory rejects missing, added or changed historical evidence; the script does not fetch substitutes.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python \
  capstone/phase21/audit_cpu.py --out outputs/phase21-cpu-recheck
```

All twenty existing automatic labels and two ROUGE scores reproduced, all twenty prompt plans matched the frozen records, and their maximum answer-input length of 135 tokens fits the proposed 128-token budget. This says nothing about future source prompts. All **84 downloaded pilot files** plus the original archive were fingerprinted unchanged. Synthetic lexical counterexamples and question-hash fixtures passed. No pretrained model was loaded. PyArrow emitted sandbox CPU-cache feature-query warnings but completed the Parquet question-column read and checks successfully.

Remaining gates: user approval of v0.1; separate authorization and review of the new debug check; pinned train-shard hashes and sufficient post-dedup capacity; CPU validation of the proposed reservation process; prospective manifest/analysis lock. The current pilot runner remains unchanged and rejects the proposed cap/evaluator changes. Phase 2.1 is a proposal, not a prepared large-scale executable experiment.
