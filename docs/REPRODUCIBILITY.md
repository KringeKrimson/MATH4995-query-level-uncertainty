# Reproducing the results

Run the [CPU quick start](../README.md#reproduce-the-work) from the repository root. Python 3.11 and torch 2.6.0 were used for local smoke validation. Upstream's historical `pyproject.toml` does not install the capstone dependencies. Per-run notebook cells and lock files specify relevant Linux/GPU pins. Use a separate environment for jobs with different requirements. The [experiment index](../experiments/README.md) maps each computation to its frozen implementation, inputs and receipts.

## Choose the required level of evidence

| Task | Entry point and inputs | Expected output |
|---|---|---|
| Verify aggregation on 10 released arrays | `python capstone/replay_reference.py --n 10 --out outputs/reference_replay.json` using the bundled first-20 GSM8K/Phi fixtures | Ten matched scores and top-right probabilities, with an independent check to 1e-12 |
| Exercise the smoke workflow on CPU | `HF_HUB_OFFLINE=1 python capstone/kaggle/validate_offline.py --out outputs/kaggle_cpu_check` with the already cached Phi tokenizer under `.hf-cache/` | Tiny-model test of both suffix modes, checkpoint and analysis checks. No pretrained model forward pass |
| Build figures and tables for the report | See [report setup](../report/README.md) | PDF report, main figures and tables using tracked aggregate evidence |
| Verify and replot the policy analysis | Commands below, with authenticated local access to the protected original result captures | Independent pair-count AUROC, harmonic AURC and threshold validation plus three regenerated plots |

For the policy analysis, use the pinned [analysis requirements](../capstone/phase32/requirements-analysis.txt). The exact protected source paths and hashes are in [the analysis code](../capstone/phase5/analyze.py) and [the receipt](../capstone/phase5/evidence/summary.json). They include the Phi development and held-out CSVs, the Phi probability arrays and Qwen development and held-out scores under `outputs/`. With those captures already present:

```sh
python capstone/phase5/analyze.py --out outputs/phase5-replay
python capstone/phase5/validate.py --analysis outputs/phase5-replay
python capstone/phase5/plot.py --analysis outputs/phase5-replay --out outputs/phase5-replay/figures
```

A fresh checkout without protected captures can inspect the tracked [evidence](../capstone/phase5/evidence/) and regenerate the report figures. Independent replay at the per-query level requires those captures. The paper's wider Table 1 replay requires upstream published data as well. [Source inventory and earlier findings](../capstone/phase5/AUDIT_AND_LITERATURE.md)

Use a disposable checkout for historical CPU validators that write validation receipts under `capstone/`. Their local protected fixtures and source refs must match the relevant phase.

## Portfolio B archive

The [scope and claim map](FINAL_RESEARCH_FREEZE.md) distinguish the December retrospective study from the original held-out tests. For review without private inputs, use the [frozen aggregate tables, figures and receipts](../capstone/portfolio_b/evidence/) at archival commit `7cb1b20`. The [replay check](../capstone/portfolio_b/evidence/reproducibility_check.json) records identical aggregate tables and figures across the two completed runs. The report build consumes these files directly.

For an authorized computational replay, the [frozen specification](../capstone/portfolio_b/PORTFOLIO_B_IMPLEMENTATION_SPEC.md) records the source gates, software and execution order. The runner resolves the sibling `.audit/` evidence, the specification at the original workspace root and protected `outputs/` captures relative to the workspace containing `query_level_uncertainty/`. The [execution receipt](../capstone/portfolio_b/evidence/execution_receipt.json) pins code and data hashes. The original source ledger also pins then-current README and report files. Use the archive-era checkout and matching workspace layout when checking that original ledger verbatim. Keep the independent aggregate and protected replay directories separate.

## Fresh GPU inference

- The [Kaggle smoke guide](../capstone/kaggle/BUNDLED_EXECUTION.md) records a verified 10-query dual-mode job. The [Colab notebook](../capstone/colab/MATH4995_phase1_smoke.ipynb) is a historical fallback.
- **Phi** used the [Phase 3 protocol](../capstone/phase3/protocol_v1.json) and [actual recovery notebook](../capstone/phase33/MATH4995_kaggle_test2000_recovery_v1.1.ipynb). The [frozen methods](../capstone/phase33/METHODS_AND_PROVENANCE.md) specify the reservation, reference-only temperature fit, custody and paired bootstrap. The plaintext JSONL ingestion fix is recorded there. Saved job wall time was 32m 10s. [Resource and validation evidence](../capstone/phase33/REPORT.md)
- **Qwen** used the [Phase 4B protocol](../capstone/phase4b/protocol_v1.json) and [sealed notebook template](../capstone/phase4c/MATH4995_kaggle_qwen_test2000_sealed_PREPARED_v1.ipynb). Actual execution enabled the launch flag of the locked template. The [run report](../capstone/phase4d/REPORT.md) records the execution, archive, independent validation and 21m 36s saved-job wall time.

Each held-out study used a single Tesla T4, FP16, batch size 1 and greedy generation capped at 128 tokens. Scientific YES/NO readouts used shared float32 arithmetic and independent numerical verification. Exact pinned revisions, prompts, stop tokens, window positions, input manifests and checks are in the protocol links. Both primary intervals used 10,000 paired correctness-stratified bootstrap draws with PCG64 seed 4995.

The notebooks document the original private capture workflow. To run them on reserved cohorts requires equivalent authorized dataset access, protected cohort files, matching reference artifacts where applicable, and researcher-controlled sealing keys and launch approval. Do not copy private keys, private output URLs or captured responses into a checkout intended for release.
