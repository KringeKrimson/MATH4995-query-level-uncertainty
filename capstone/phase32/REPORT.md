# Phase 3.2 — development500 results and final-test readiness

24 October 2026, Hong Kong. **One complete development GPU experiment independently PASS.** [Actual private Kaggle saved version361672148](https://www.kaggle.com/code/sushobhanrai/math4995-g-development500-v1?scriptVersionId=361672148), version1, submitted once through in-app browser **Save Version → Save & Run All**. No interactive execution or retry; reference and prior debugging jobs were not rerun. The sealed test remains untouched.

## Execution and scientific identity

Actual runtime source `36702cb48b573bf4c287ac7eafe17c6eeec64489`, prepared notebook commit `d62f8d8206f64016fe6b45e29d615820b69ee045`. All seven downloaded saved code cells match the prepared notebook. SDK metadata separately confirms private notebook, Internet on, exactly the private development input, GPU enabled and T4 machine. Platform T4 x2 exposes **only GPU0** to the process; one Tesla T4/model allocation, original FP16 backbone, batch one, eager attention and the same pinned Python3.11.13 / Torch2.6.0+cu124 / Transformers4.49.0 stack.

Phi-3-mini-4k-instruct revision `f39ac1d28e925b323eae81227eaba4464caced4e`; exact reserved 500 development rows, no substitutions or reference/test mix-up. Frozen two-example answer/assessment prompts, greedy128 budget/stops and full-answer evaluation; one shared answer/label/assessment cache across R0–R3. Reference-position reconstruction keeps final three positions and all 33 returned entries. Centers32/2 and locality1 unchanged. No gold reference is placed in the generation or assessment prompt. The concrete examples and full historical scoring environment remain unrecovered; this prospective train-source study is not direct Table1 reproduction.

R0 raw; R1 per-state scalar RMS-only; R2 pretrained final RMSNorm including channel gains on nonfinal entries; R3 fixed positive reference temperatures. Final already-normalized returned state is retained unchanged. Common scientific projection/sigmoid is CPU float32, one thread; aggregation float64. Original GPU FP16 IC remains a separate precision branch.

Temperature SHA256 **`020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c`**, exactly the actual reference500 artifact. No development fitting, threshold/center/prompt tuning, answer regeneration by readout or winner selection.

## Independent validation

[Aggregate audit/results](evidence/development_summary.json), [separate saved-analysis replay](evidence/analysis_replay.json), [archive receipt](evidence/archive_integrity.json), [GPU receipt](evidence/gpu_run_receipt.json).

- Exactly 500 unique reserved development IDs; zero missing/extra/duplicate IDs; twenty intact chunks of 25, every1,000 archived query-file member independently compared with raw files.
- Full source/alias rows, generation/assessment prompts and token IDs, answer-token decoding, stops/caps, primary/supplementary labels, three selected positions, shapes33×1×3×3072 / logits33×3×2 / probability grids33×3, finite values and checksums passed.
- Shared state/answer/label identity and **bitwise final-row/top-right equality** across all four scientific readouts passed. Original IC, all scientific projections, sigmoids, attenuation/IC and frozen-temperature division independently reconstructed. Raw bytes remained unchanged.
- Largest scalar IC error **2.22e−16**, both original and scientific. Original saved FP16 logits → CPU probability replay maximum **0.00024414**, within frozen0.001 tolerance. Scientific float64-reference margin max absolute errors: R0 **1.138e−4**, R1 **2.124e−5**, R2 **2.304e−5**, R3 **2.373e−7**; original mixed absolute/relative comparisons passed. Scientific sigmoid error≤8.87e−8. No check or tolerance was weakened.
- Local artifact audit equals Kaggle's saved audit. All IC/naive/top-right AUROCs were replayed with an independent positive-negative pair formula. The 10,000-draw interval was independently reproduced with pair-win matrices and bootstrap class counts rather than rank-resampling arithmetic.

## Exploratory development result

Primary reconstructed canonical-reference ROUGE-L F1>0.3: **226 correct /274 incorrect;45.2%**. These are lexical proxy labels, not adjudicated semantic truth. Every readout uses these same labels.

| Scientific readout | IC AUROC | Naive-average AUROC | Shared top-right AUROC |
|---|---:|---:|---:|
| R0 raw | 0.662667 | 0.651573 | 0.652300 |
| R1 RMS-only | 0.666737 | 0.640059 | 0.652300 |
| R2 full final RMSNorm | 0.661343 | 0.592807 | 0.652300 |
| R3 reference temperatures | 0.667334 | 0.647019 | 0.652300 |

**Predefined contrast R2−R0 = −0.001324 AUROC**, exploratory95% paired correctness-class-stratified query percentile bootstrap interval **[−0.015713,+0.012968]**,10,000 replicates, PCG64 seed 4995, shared indices across methods. It crosses zero and both practical boundaries±0.01: **inconclusive**, not evidence of equivalence or a held-out effect. The fixed n=2,000 primary analysis remains unchanged. Original FP16 IC AUROC **0.662716** is a separate reproduction/precision diagnostic; common R0 differs in per-query IC by at most0.004015 without a substantial AUROC discrepancy here.

The analysis definitions were fixed before downloaded development outcomes were accessed; [development analysis spec](development_analysis_spec_v1.json). No method, evaluator, temperature, center or sample size was selected from these results.

## What changes despite similar IC AUROC?

[Method table](evidence/method_comparison.csv), [all 396 cell diagnostics](evidence/cell_diagnostics.csv), [layer scales/contributions](evidence/layer_summary.csv), [figures](figures/scale_score_auc_diagnostics.pdf).

- **Aggregate rankings change:** R2 vsR0 Spearman0.95928,9,748 strict reversals among124,750 query pairs. At25% coverage(k=125), R0 accepts46 errors(36.8%); R2 accepts41(32.8%); overlap108/125, **13.6% churn**. These are descriptive, with no independent threshold calibration or fallback-D implementation. R1/R3 each accept41 errors and have9.6% churn relative toR0; no policy is selected.
- **Pure layer scale can change aggregate ranking:** R3 has identical margin rankings at all 99 cells(Spearman1, zero strict margin reversals), but6,480 aggregate pair reversals(Spearman0.98044). Positive temperature division preserves single-cell ordering mathematically; sigmoid and weighted summation across different cells need not preserve query ordering after aggregation.
- **Numerical ties matter:** across49,500 probability cells, R0 has 1,878 exact ones and 3 zeros; R1 has 14 ones, R2 has 288, R3 has no endpoints. R3 breaks192,007 cell×query-pair probability ties and creates one, with no strict cell-order reversals. These are summed pair-cell events, not independent examples. R3 probability-cell AUROC changes range−0.0000323 to+0.060784 despite invariant margin ranks; this is a tie/saturation effect rather than new underlying cell discrimination.
- **RMS-only versus gamma:** R1 divides each query/token state by its own RMS, so its scale factor can change cell ordering across queries. R2 additionally applies learned channel gains. Cell rank correlations, R1-relative margin correlations, state-RMS variation and margin scales are retained separately; neither effect is treated as a fixed scalar temperature. R1/R2 margin rank correlations withR0 have medians0.99791/0.99448, with some lower cells≈0.74695.
- **Aggregation attenuates intermediate changes:** final returned row has 72.133% of layer weight and the unchanged top-right cell 52.037% of total weight. This anchors IC to a common final readout. Naive R2 AUROC changes by−0.058766 while weighted IC changes by−0.001324. This is a descriptive aggregation interaction; the development interval does not establish practical robustness. R2 mean IC rises0.45752→0.57650 without improved IC AUROC. No calibration/semantic-certainty claim follows from score levels.

![Margin scales, score distributions and AUROC](figures/scale_score_auc_diagnostics.png)

Additional publication exports: [mean probabilities and cell AUROCs](figures/readout_heatmaps.pdf), [cell discrimination/rank changes](figures/cell_discrimination_and_ranking_changes.pdf), [paired IC distributions](figures/aggregate_score_pairs.pdf). White correlation cells denote undefined correlation for constant inputs; they are not missing records. Cell analyses are descriptive, without per-cell significance/winner selection.

## Evaluator and generation limits

[Detailed bounded qualitative review](EVALUATOR_AND_GENERATION_REVIEW.md). Primary226/500(45.2%); strict alias EM185/500(37.0%),53 disagreements; maximum-alias ROUGE248/500(49.6%),22 disagreements; continuous max-alias token F1 mean 0.46420. Strict-label R0/R2 IC AUROC0.651840/0.650450; max-alias target0.654970/0.652298. The evaluator remains fixed; these supplementary targets are sensitivity checks.

Median 5 generated tokens, mean 13.998, range 2–128;496 EOS endings, **four 128-token cap hits**, all negative under the automatic evaluators. Forty-eight responses exceed20 whitespace-separated words; all 48 are primary-negative. Three are multiline. The 48-response group is a descriptive predeclared reporting flag, with no exclusions. Full-answer ROUGE precision penalties, spelling/diacritics/morphology, alias breadth and shared-word false positives remain material measurement limitations. No outputs were shortened, regenerated, relabeled or corrected. These observations constrain interpretation to the approved lexical target; they do not invalidate the fixed shared-label numerical comparison.

## Runtime, persistence and replay

| Measured quantity | Value |
|---|---:|
| Saved-job wall time | **669.0s (11m09s)** |
| Model loading | 41.394s |
| Sum synchronized generation | 275.149s |
| Sum synchronized assessment | 58.390s |
| Sum scientific CPU readouts | 3.197s |
| Peak PyTorch allocated / reserved VRAM | **7.328 /7.426 GiB** |

Segments exclude setup, model downloads, other validation, checkpoint/archive I/O; allocator metrics are not whole-device memory. Only one model allocation/pending500 session. No GPU retry or resumed GPU job was required.

Complete archive **568,642,193 bytes**,1,072 members /601,113,063 uncompressed bytes. SHA256 **`159b0513ed90367c0d1a5fe0e47b0ea1a74d4076b5d9dbc78bf49f294e2ecc17`**. ZIP CRC, duplicate/path/symlink checks passed. Durable private Kaggle saved-version output plus local ignored `outputs/phase32-execution-2026-10-24/gpu-version-361672148/`; raw root `raw/math4995-g-development-v1/`. Independent analysis, per-example table, full private qualitative cases, PNG/PDF/SVG and plotting arrays are in `outputs/phase32-execution-2026-10-24/independent-analysis/`. Raw data/tensors/private keys remain outside Git.

Reproduce locally on CPU using the pinned scientific sources:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false .venv/bin/python capstone/phase32/analyze_development.py --base outputs/phase32-execution-2026-10-24/gpu-version-361672148/raw/math4995-g-development-v1 --out outputs/phase32-execution-2026-10-24/independent-analysis
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python capstone/phase32/verify_analysis.py --analysis outputs/phase32-execution-2026-10-24/independent-analysis
.venv/bin/python capstone/phase32/plot_development.py --analysis outputs/phase32-execution-2026-10-24/independent-analysis
```

For recovery, download the complete saved-version ZIP and verify the recorded checksum before safe extraction. Keep raw output immutable and independent reports outside it. The development runner validates exact source/runtime/cohort/data/temperature identities and all committed queries before resuming; a complete checkpoint allocates no model. There is no reason to rerun this complete experiment. Hard VM loss before Kaggle output capture remains an explicit limitation of future runs.

## Final-test readiness and current boundary

**GO to request a separately authorized fixed-protocol test2000 capture**, scoped to sensitivity under the approved reconstructed lexical evaluator. No implementation or numerical inconsistency was found. The development result neither selects a normalization nor resolves the held-out question. All model/prompt/evaluator/generation/readout/aggregation settings and the reference temperature file are reaffirmed; original final state remains unchanged.

[Prepared final-test workflow and exact execution/sealing guide](TEST_EXECUTION_GUIDE.md). CPU checks cover the same validator on all 500 exposed development caches, authenticated encryption/tensor round trips, wrong-key/query/tamper rejection, synthetic2000 encrypted atomic checkpoints/80 chunks, restore, complete-checkpoint/no-model behavior and pre-access authorization gates. A process audit hook blocked access to the actual reserved test source during CPU preparation. Metadata IDs/hashes were used; **no actual test question/reference/outcome was loaded, generated or unsealed**.

Outputs seal on disk using a public key; the private key stays only in ignored local mode600 storage. Public integrity checks cannot independently audit encrypted scientific content, so full test validation/analysis are explicitly deferred until authorized local unsealing under the unchanged code/analysis lock. No test outcome analysis runs automatically.

Expected next resource envelope: one 16 GiB T4(GPU0), roughly8–10 GiB at development-like lengths, **allow30–60 minutes estimated** for 2,000 generation+assessment queries, sealing, setup and I/O. Extrapolation uses observed development generation/assessment costs; actual sealed-test token lengths/workload are unknown and were not inspected. No truncation, sample replacement or parameter changes are allowed if an engineering issue occurs.

**Stop here:** no test GPU execution, raw-test export/upload or unsealing is authorized now. No manual account action is needed. The next user instruction must authorize test execution and any subsequent unsealing/analysis; one explicit instruction can authorize both in order. Until then, preserve the seal and the fixed n=2,000,10,000 paired bootstrap and±0.01 primary margin. PrimaryG, fallbackD and alternativeE remain unchanged.

[Final integrity receipt](evidence/final_integrity.json) verifies unchanged raw development checkpoints after analysis/CPU sealing tests, immutable temperatures/cohort and protected scientific sources. [Sealed-workflow CPU evidence](evidence/sealed_test_cpu_validation.json) and [metadata-only preflight](evidence/test_metadata_preflight.json) distinguish synthetic preparation from actual test inference. The prepared notebook's source/input pins and offline fixtures are recorded in `evidence/test_notebook_preparation.json` and `evidence/test_notebook_validation.json`.

Prepared test runtime/source bundle pin: `1a293cc1d8efb645d5d4d74987db909cc6929718`; code/analysis lock SHA256 `6efc789d647798b3ef685907b90f4a0eabcf829b5c9c160def6e670e07a7666d`. [Test-notebook preparation receipt](evidence/test_notebook_preparation.json) and [executed CPU notebook fixtures](evidence/test_notebook_validation.json) verify all7 code cells compile/unexecuted, exact source/public-key/cohort/temperature/analysis pins, encrypted restore/partial archive and rejection of a private-key attachment. Fixture input checksum substitution was synthetic only; delivered reserved checksum is unchanged. No test source/export was read or uploaded. The optional nbformat validator library was unavailable; direct JSON/structure checks, compilation and executed CPU fixtures were used.
