# Phase4C — Qwen development100 execution and independent validation

**PASS. Executed26 October2026; local audit completed27 October2026 (Hong Kong).** Exactly one pretrained development experiment, one model allocation,100 unique reserved questions, four valid chunks. No test inference or unsealing. [Private saved version362500669](https://www.kaggle.com/code/sushobhanrai/math4995-qwen-development100-v1?scriptVersionId=362500669). [Validation](evidence/validation.json), [full compact statistics](evidence/development_summary.json), [submission/provenance receipt](evidence/submission_receipt.json).

## Execution and independent checks

The existing private Kaggle account ran **Save Version → Save & Run All**, FP16 Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, one visible Tesla T4 (`CUDA_VISIBLE_DEVICES=0`), batch1. Source remained `40a3c9b`; original prepared notebook remained untouched. The execution copy changed only the launch flag False→True. Every saved cell's source matches that copy. The original preparation-only explanatory prose remains in the executed notebook; the Phase4C authorization and execution receipt supersede that prose. Dataset and notebook privacy were visibly verified. Only source/history and development rows were uploaded; no test input, private key or model weights were uploaded.

A draft ConcurrencyViolation appeared after Save, while saved version1 was visibly running. It was not resubmitted. An unrelated account interactive session was left alone. Native logs contain duplicate rendering of some setup messages; the capture manifest records exactly one model allocation/session,100 records and four chunks.

The exported notebook metadata has `isGpuEnabled:false` alongside `accelerator:nvidiaTeslaT4`. This inconsistent export flag is preserved transparently; it is not used as execution evidence. Native saved-job logs, the isolated runtime's `Tesla T4`/CUDA identity and successful allocation/one-visible-device assertions establish actual GPU execution. Both host drivers are listed by `nvidia-smi`, while the process sees onlyGPU0.

The first ten durable checkpoints passed the independent mathematical/evaluator gate before query11. Local replay then verified all100 IDs/order, question hashes, complete prompt messages/serialization/offsets/token IDs, generated text/stops, labels,37×6 probability/logit/margin grids,37×1×6×2048 FP16 states, learned gamma/head context, source/runtime/model/tokenizer hashes, native FP16 diagnostics, RMS provenance and all chunk/record checksums. Final-entry states and R0/R2 logits/margins/probabilities remain bitwise shared. All317 protected prior files and every frozen source hash remain unchanged.

Independent NumPy float64 reconstruction, separately from the runner's PyTorch float64 checks, found maximum margin error **2.05×10⁻⁵**, only0.059 of its allowed tolerance. Sigmoid error≤8.81×10⁻⁸; IC scalar reconstruction error≤2.22×10⁻¹⁶; attenuation identity error≤1.67×10⁻¹⁶. Native saved-logit softmax replay error≤0.0002442, below0.001. The locally recomputed saved summary and independent pairwise AUROC/10,000-draw bootstrap replay agree exactly within the frozen tolerances.

The183,572,129-byte raw ZIP passed SHA256 `b0323eb837f1d531bbc4eef6d50d7cc9fd84d1a713ed99962cc098fe044495d5`, CRC, path/symlink checks and250 unique members. Download/approval delays occurred after successful GPU completion. Small files/logs came through the official SDK; slow whole-file transport required bounded byte ranges and the full original SHA check. Signed URLs were never persisted. No transport problem caused a GPU rerun. [Archive receipt](evidence/archive_verification.json).

## Exploratory development results

The frozen primary target is **canonical-reference ROUGE-L F1>0.3**, not semantic correctness. Positives39, negatives61; lexical accuracy **39%**. The historically exact evaluator has not been recovered.

| Readout | R0 AUROC | R2 AUROC | Rank Spearman | Top25 overlap | Lexical errors R0/R2 |
|---|---:|---:|---:|---:|---:|
| Weighted IC |0.737705|0.738546|0.998620|25/25|8/8|
| Intermediate-only |0.741488|0.745691|0.988059|24/25|8/8|
| Naive mean |0.715427|0.759142|0.904554|21/25|9/7|
| Shared top-right |0.682640|0.682640|1|25/25|8/8|

Primary R2−R0 difference **+0.00084069**, paired class-stratified percentile95% interval **[−0.00714586,+0.00798655]**,10,000 PCG64(seed4995) replicates. This is **exploratory development evidence**, not the prospective test result or a new confirmatory equivalence claim. Class counts are small; no effect size, CI or evaluator result selected continuation or changed a setting.

Weighted ranking has58 strict pair reversals of4,950 possible pairs; intermediate-only198; naive mean607. Accepted-set churn is0%,4% and16%, respectively. The native FP16 diagnostic weighted AUROC is0.737705; native intermediate-only0.741068, naive0.715847 and top-right0.682850. Scientific float32 and native FP16 are separate computations: their maximum probability difference is0.006706, logit difference0.03712 and weighted-IC difference0.003611. They are not asserted bitwise equivalent.

### Attenuation, ranking and saturation

For each query and variant, `IC = shared_final + 0.2786650931040068 × intermediate_only`. The final layer has0.7213349068959932 mass, giving exactly `ΔIC = 0.2786650931040068 × Δintermediate_only`. Mean absolute intermediate change is0.215005 versus weighted0.059914; maxima0.889023 versus0.247740. **Small AUROC sensitivity does not mean small absolute score changes or calibrated confidence.** The deterministic scalar attenuation neither proves rank stability nor bounds AUROC changes. The empirical rankings supply the separate robustness observation.

![Exact attenuation and paired scores](evidence/attenuation.png)

Red marks primary lexical positives; blue marks lexical negatives. The left line is the deterministic attenuation identity, not a fitted relationship.

![All returned-entry and suffix-position diagnostics](evidence/cell_diagnostics.png)

R0 has zero exact-zero/one probabilities across22,200 cells; R2 has200 exact ones and no exact zeros. Five R2 cells have probability AUROC different from margin AUROC because finite-precision sigmoid can create ties. Five cells per variant are constant across queries, consistent with shared structural suffix embeddings at entry0. Undefined constant-cell correlations are blank. [All222 paired cell diagnostics](evidence/cell_comparison.csv) preserve unique counts, margin/probability AUROCs and saturation. No layer/token was selected from these results.

The six-position protocol remains frozen: last question token plus five ChatML suffix tokens. Last-three structural positions carry99.9911% of token weight; direct weight on the last question token is≈1.002×10⁻¹¹. Later suffix states have the question in their causal context; entry0 token embeddings do not themselves mix preceding context. No inference of directly comparable Phi/Qwen representations is warranted.

### Evaluator and generation sensitivity

Strict official-alias EM yields37 positives, four disagreements with primary (three primary-only, one alias-only). Max-alias ROUGE yields40 positives, one disagreement. Mean continuous max-alias token F1 is0.384667. Weighted AUROCs under strict EM are0.738739/0.740026; under max-alias ROUGE0.731250/0.732083. These diagnostic targets do not replace the frozen primary target.

Manual review, **without changing any automatic label**: the alias-only answer matches an official alternative name; one primary-only response names a different band but receives ROUGE credit solely from “The”; another appends “Bridge” to the reference; another omits a middle initial. This illustrates both lexical false-positive behavior and incomplete-alias/lexical-target limits. Historical factual details in the question wording were not independently re-adjudicated. Full questions/references/aliases/outputs and automatic labels are retained in the ignored local `independent-analysis/evaluator_disagreements.json`; no new semantic labels were created.

All100 generations ended with EOS, zero empty answers, zero128-token caps. Token lengths including stop: minimum2, median4,95th percentile6.05, maximum29; mean4.26. No extraction, retries or corrections were applied.

## Measured resources and next-stage feasibility

| Measurement | Actual |
|---|---:|
| Kaggle native saved-job wall time |305.1s (5m05s)|
| Papermill execution duration |290.612s|
| Environment cell |163.909s|
| Model load, including model download |37.111s|
| Generation / assessment |19.632s /5.480s|
| Scientific readout CPU / complete query compute |0.540s /27.871s|
| Generated tokens including stops / throughput |426 /21.70tokens/s|
| Peak allocated / reserved GPU memory |5.897 /7.477GiB|
| Frozen test2000 load+compute projection |706.026s (11m46s)|

Reserved memory is below13GiB; the frozen `loading +1.2×2000×mean(query_seconds)` projection is below4h. The20% allowance is a fixed heuristic, not a prediction interval. Setup, encrypted persistence, output capture/download and provider availability are additional. The measured query26–100 residual between native chunk commits, after subtracting query compute, is7.410s; it includes checkpoint/chunk compression, gates and log scheduling. An isolated per-write timer was not saved and cannot be recovered exactly. Cell5 total91.213s includes loading, computation, persistence and packaging; cell6 audit/analysis/packaging25.039s.

Allow approximately20–30minutes for a future saved test batch including setup/capture, subject to quota and provider conditions; compute itself projects≈12minutes. One T4 is sufficient under the measured development conditions. Expect roughly2GiB of sealed query artifacts. Local transfer was unusually slow in this session, so artifact retrieval can dominate elapsed project time without consuming continued GPU inference. Confirm fresh free quota before a future submission; the earlier quota widget is not treated as a guarantee.

## Phi comparison and decision

Frozen Phi held-out2000 weighted ΔAUROC was+0.0017433 (95% interval[−0.0056435,+0.0090074]), with13.2% top-quarter churn. Its post-hoc intermediate-only change was−0.0258822 with31.6% churn. Qwen development100 shows a small weighted AUROC change and no weighted selection churn, but **much smaller intermediate ranking/selection disruption**; naive AUROC moves upward here, unlike the Phi direction. This partially echoes the weighted robustness pattern; it does not establish that the entire Phi pattern generalizes. Architecture, cohort, tokenizer/serialization, positions, answers and lexical-label distribution all differ. Absolute cross-model AUROC differences are not controlled architecture effects.

**GO on implementation and measured resources for a separately authorized test2000 capture.** No success threshold was applied to development AUROC. Preserve the original R0/R2 contrast,±0.01 practical margin,10,000 paired stratified bootstrap, fixed labels/aggregation, coverage/ties and predetermined sample size. The frozen test input's byte hash remains unchanged; its outcomes do not yet exist. The [prepared encrypted notebook](MATH4995_kaggle_qwen_test2000_sealed_PREPARED_v1.ipynb) has its launch flagFalse, compiles, and fails before I/O when disabled. No test notebook/input was uploaded or run. [Next-stage guide](TEST2000_PREPARATION.md).

## Durable files and replay

Raw artifacts remain outside Git at `outputs/phase4c-execution-2026-10-26/`: `range-download/` contains the complete ZIP; `raw/math4995-qwen-development100-v1/` contains all records/chunks/source/runtime; `small-download/` contains native logs, saved audit and analysis; `saved-notebook/` contains the executed notebook; `independent-analysis/` contains local figures, summary, paired cell table and full per-example diagnostics. The source/input upload remains the private Kaggle dataset `sushobhanrai/math4995-qwen-development100-source-v1`, version1. Only compact non-sensitive analysis/evidence and CPU helpers enter Git.

CPU replay from the repository root:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python capstone/phase4c/audit_and_analyze.py \
  --capture outputs/phase4c-execution-2026-10-26/raw/math4995-qwen-development100-v1 \
  --data outputs/qwen-development100-input-v1/qwen-development100.jsonl \
  --saved-analysis outputs/phase4c-execution-2026-10-26/small-download/qwen-development100-analysis \
  --out outputs/phase4c-execution-2026-10-26/replay-analysis
```

The archive verifier refuses to merge extraction destinations. The analysis does not load model weights or read test data. Earlier Phi scientific results, authors' code, Phase4A/4B locks and Colab fallback remain untouched.
