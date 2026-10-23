# Real Kaggle GPU smoke: PASS, independently verified

Executed 23 October 2026 on private Kaggle saved version **361482198**: [saved notebook](https://www.kaggle.com/code/sushobhanrai/math4995-kaggle-dual-smoke?scriptVersionId=361482198), [outputs](https://www.kaggle.com/code/sushobhanrai/math4995-kaggle-dual-smoke/output?scriptVersionId=361482198). The run used the exact repository source at `3a09e266c1c72f324048e34f4d5e74b2e13c9b52`, verified from a credential-free private Git bundle. No authors' source, original smoke pipeline, model revision or scientific computation was changed.

## Execution and evidence

Kaggle completed Save & Run All in **288.3 seconds** (4m 48s). It used one visible Tesla T4, FP16 Phi-3-mini-4k-instruct, batch one, and **one shared model allocation**. Preflight measured 14.562 GiB usable device memory. Model loading, including download, took 49.601 seconds; the inference/checkpoint/context wrapper took 73.326 seconds. Summed per-query original-readout timings were 1.455 seconds current / 1.138 seconds reference, excluding model loading, file serialization and archive writes. Peak allocated memory was **7.306 GiB**; peak reserved memory was **7.381 GiB**. These smoke timings do not benchmark answer generation.

The complete archive was downloaded from the saved version and copied into the project:

`outputs/kaggle-execution-2026-10-23/gpu-version-361482198/math4995-checkpoint.zip`

It is **9,879,300 bytes**, SHA-256 `51d2cb8114d8dc620b82afd0985ce745573a2551ecf7e79d5bf0f67ac6f43f20`. The expanded artifacts are beside it under `math4995/`. Large tensors and the archive are ignored by Git. Small measured results are committed under `capstone/checks/kaggle_gpu_smoke_2026-10-23/`, with the independent audit in `capstone/checks/kaggle_gpu_audit_2026-10-23.json`.

Both `execution_status.json` and `analysis/diagnostics.json` report `GPU_SMOKE_PASS`. Local reanalysis independently reproduced the saved comparison CSV and heatmap CSVs. The downloaded tensor files were opened on CPU with `weights_only=True`; validation confirmed:

- Exactly ten identical paired questions / twenty actual pretrained mode records, one model allocation, pinned model/repository identities, and a clean scientific source checkout.
- 33 returned entries (embedding, intermediate residual entries, final already-RMSNorm entry); selected P(YES) dimensions 33×2 / 33×3 and selected hidden-state dimensions 33×1×2×3072 / 33×1×3×3072.
- FP16 selected states and Yes/No logits, finite numerical values, valid probabilities, Yes=3869 / No=1939 decoding, exact selected positions, normalized original attenuation weights, and exact independent IC reconstruction (maximum observed error **0**).
- All twenty tensor checksums, source-snapshot checksums and compact-context checksum valid. CPU FP16 softmax replay from saved logits matched all selected probabilities exactly (maximum observed difference **0**).
- Preserved original/FP16 output-head Yes/No rows, final RMSNorm gamma and epsilon, tokenizer/model config, installed Phi source and runtime manifests. No normalized readout variants or temperatures were computed.

## Observed mode discrepancy

| Metric, averaged over ten questions | CURRENT_CODE_BEHAVIOR | PAPER_REFERENCE_BEHAVIOR |
|---|---:|---:|
| Top-right P(YES) | 0.950684 | 0.792041 |
| Naive selected-grid average | 0.643593 | 0.546332 |
| Original IC | 0.745708 | 0.506386 |

| Source index | Current IC | Reference IC | Reference − current |
|---|---:|---:|---:|
| 0 | 0.727154 | 0.360950 | −0.366204 |
| 1 | 0.756068 | 0.778308 | +0.022241 |
| 2 | 0.737326 | 0.408046 | −0.329281 |
| 3 | 0.671105 | 0.395015 | −0.276090 |
| 4 | 0.759733 | 0.748906 | −0.010827 |
| 5 | 0.752687 | 0.524570 | −0.228118 |
| 6 | 0.770318 | 0.518456 | −0.251862 |
| 7 | 0.763515 | 0.400991 | −0.362524 |
| 8 | 0.770031 | 0.558590 | −0.211441 |
| 9 | 0.749143 | 0.370031 | −0.379112 |

Mean IC difference is **−0.239322**, sample standard deviation 0.142185; nine differences are negative, one positive. Eight queries shift by more than 0.10. Each query has at least one shared-suffix layer probability shift greater than 0.25. Example 9 additionally flags a near-saturated current top-right P(YES) of 0.991699. These are scientific review flags, not failed numerical contracts.

The current API retains only **two** tokens, `<|end|>` and `<|assistant|>`, because its literal closing ` </Question>` supplies the last `Question` marker used by the extractor. Both enter IC, at suffix-relative positions −2 and −1. The reference wrapper removes only that closing suffix, so the extractor retains 29–121 tokens in these questions; evaluation selects the final **three**, `?`, `<|end|>`, `<|assistant|>`, at −3, −2, −1. All absolute positions, token IDs/strings and complete prompts are in each record and in `analysis/analysis.html`.

Layer indexing, output head, Yes/No IDs, P(YES) computation and layer-weight vector are identical. The normalized token-weight vectors differ because the selected windows contain two versus three tokens: current `[0.268941, 0.731059]`; reference `[0.013213, 0.265388, 0.721399]`. These differences combine **changed prompt context and changed selected token sets/normalization**. They cannot identify a pure token-selection effect. The shared-suffix probability differences directly show context sensitivity within this paired experiment.

Both the public API and the reconstructed reference mode ran successfully. This establishes the reproducible pinned model-to-IC execution path and durable intermediate artifacts. It does **not** recover the unknown historical system prompt/model environment, reproduce Table 1, establish answer correctness/AUROC, evaluate a normalization variant, or show that either score is a better uncertainty estimator.

## Setup fixes and next milestone

The initial imported saved version **361464935** stopped in its first cell because `GH_TOKEN` was absent; no model load or inference occurred. The controlled retry used a private source bundle and isolated Python 3.11.13 / PyTorch 2.6.0+cu124, preserving the existing Transformers and other scientific pins despite Kaggle's Python 3.13 base image. Only setup cells 1–2 changed; cells 3–7 remain byte-identical to the prepared notebook. See `BUNDLED_EXECUTION.md` and the bundled validation JSON. The Colab fallback remains unchanged.

A separate **20-query Phi–TriviaQA baseline debugging pilot** is now proposed in `capstone/triviaqa/PROTOCOL.md` and `protocol.json`, with pinned cohort, concrete two-example prompts, greedy generation, strict official-alias labels, raw top-right/naive-average/IC, checkpoints and CPU AUROC intervals. Tokenizer/CPU fixture validation is recorded separately. No pretrained TriviaQA run has been launched; no future 3,000-query research partition or Extension G implementation was created. The new prompt/examples/label protocol should be reviewed before that next job.

To inspect this completed smoke, open the saved version's Output and download the archive, or open the retained local `math4995/analysis/analysis.html`. There is nothing missing to resume. If deliberately resuming a partial copy, attach this saved notebook output together with the private source input, keep the same pinned environment/source, and follow `KAGGLE_GUIDE.md`; complete matching records are skipped without another model allocation. Do not launch a fresh clean Save & Run All just to view results.
