# Phase 4A — contribution strengthening

26 October 2026. **CPU analysis complete and validated. No new pretrained GPU experiment, new cohort reservation or change to the Phase 3.3 result.**

The central finding is an exact estimator decomposition: `IC = shared final contribution + 0.278665 × intermediate-only score` at original α=1. Therefore R0/R2 score differences shrink by exactly 72.13% relative to the corresponding intermediate-only score. This does **not** imply AUROC or ranking invariance.

On the already unsealed Phi test2000, newly **post-hoc exploratory** intermediate-only R0/R2 AUROC changes by −0.025882, with 31.6% accepted-set churn; weighted IC changes by +0.001743, with 13.2% churn. The old confirmatory estimate/CI is preserved. Fixed exploratory α=0.5/1/2 plus naive diagnostics, saturation and independent validation are complete.

| Deliverable | Location |
|---|---|
| Compact mechanistic findings and exact derivation | [MECHANISTIC_FINDINGS.md](MECHANISTIC_FINDINGS.md) |
| Aggregate table, weights, protected-input checksums | [comparison.csv](evidence/comparison.csv), [mechanisms.json](evidence/mechanisms.json) |
| Three scientific figure families, PNG/PDF/SVG | [figures](figures/) |
| Qwen license/native architecture/tokenizer/VRAM assessment | [QWEN_FEASIBILITY.md](QWEN_FEASIBILITY.md) |
| Tokenizer/config hashes and random CPU architecture test | [qwen_cpu_audit.json](evidence/qwen_cpu_audit.json), [full synthetic prompts](evidence/qwen_prompt_fixtures.json) |
| One prospective second-model study | [PROSPECTIVE_REPLICATION_v0.1.md](PROSPECTIVE_REPLICATION_v0.1.md), [machine-readable proposal](prospective_protocol_v0.1.json) |
| Originality/literature, options, effort and mentor questions | [RESEARCH_VALUE.md](RESEARCH_VALUE.md) |
| Independent validation and limitations | [VALIDATION.md](VALIDATION.md), [validation receipt](evidence/independent_validation.json) |

**Recommendation:** mechanisms plus one prospective Qwen2.5-3B validation, 100 development + 2,000 untouched test, with no favorable-outcome model/protocol selection. One T4 in FP16 appears feasible (5.748 GiB weights; estimated 8–11 GiB working allocation), but remains untested on pretrained Qwen. The audited native suffix requires a proposed six-position adaptation; native ε is10⁻⁶. Non-commercial academic research is permitted by its pinned research license, subject to its terms.

Allow ~4–5 working days / one week calendar for implementation, CPU reservation, development, test and independent audit if approved. GPU allowance is an **unmeasured estimate** of 45–120 active minutes, reserving 2–4 hours including setup/headroom. With roughly25–27 days remaining, B fits a bounded schedule while retaining writing time. Seek mentor approval of framing, model/license, suffix adaptation, sample size and ±0.01 margin before implementing/executing the new study. Current GPU launch recommendation: **NO-GO until that approval and future development gates**.

## CPU replay

From the repository root with the existing `.venv`, these commands read frozen local inputs and write only Phase4A outputs. No pretrained model is loaded. Raw caches are intentionally absent from Git.

```bash
.venv/bin/python capstone/phase4a/mechanisms.py --out outputs/phase4a-2026-10-26/mechanisms
.venv/bin/python capstone/phase4a/audit_qwen_cpu.py --metadata outputs/phase4a-2026-10-26/qwen-metadata --out capstone/phase4a/evidence
.venv/bin/python capstone/phase4a/plot_mechanisms.py --analysis outputs/phase4a-2026-10-26/mechanisms --out capstone/phase4a/figures
.venv/bin/python capstone/phase4a/verify_outputs.py --analysis outputs/phase4a-2026-10-26/mechanisms --original outputs/phase33-execution-2026-10-24/heldout-analysis --out capstone/phase4a/evidence/independent_validation.json
```

The Qwen metadata directory is the nine-file allowlisted public snapshot at the pinned revision; it contains tokenizer/config/license/weight-index files, no pretrained weight shards. The readout arrays and all query-level plot data remain private/ignored. Only aggregate evidence, figures, CPU code, synthetic fixtures and documents are committed.
