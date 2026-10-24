# Phase 3.1 — actual reference 500 PASS; development preparation

24 October 2026, Hong Kong. Exactly one authorized assessment-only saved GPU job completed, followed by independent validation of the downloaded artifacts. No retry, answer generation, correctness evaluation, development inference or test unsealing occurred. The prior debugging runs were not repeated. The authors' source, baseline policies, original Colab fallback and pinned Phase 3 scientific implementation remain unchanged.

[Successful private Kaggle saved version 361650788](https://www.kaggle.com/code/sushobhanrai/math4995-g-reference500-v1?scriptVersionId=361650788). Submitted through Firefox **Save Version → Save & Run All**, source `771d8888a30d2341cab6ba6ebce407da41ed9354`, notebook commit `881894a1ce409b4b4567cf73b9ba7efd1ff9dc7c`. Notebook and input dataset privacy verified. Kaggle's T4 x2 setting exposed **only GPU0** to the process; one Tesla T4 and one FP16 model allocation were used. No shared VRAM assumption.

## Verified extraction

[Independent downloaded audit](evidence/independent_audit.json), [execution/download receipt](evidence/gpu_run_receipt.json), [CPU auditor](audit_reference.py).

- **500/500 unique reserved reference IDs**, zero missing/extra/duplicate IDs, exact manifest membership; twenty intact chunks of 25, all 1,000 query-file archive members independently checked against raw records.
- Every prompt/token plan, YES/NO IDs, final-three positions, 33 returned entries, FP16 selected states/logits/P(YES), original attenuation/IC, CPU-float32 raw logits/margins, tensor hashes, source/model/library/head-context provenance checked. Assessment length94–207 tokens. No gold aliases/canonical references, model answers or correctness labels in reference records or reference input.
- Scalar original IC reconstruction maximum error **2.22e−16**. Saved FP16 logits → CPU probability replay maximum error **0.00024414**, within the existing0.001 mixed-kernel probability tolerance. Independent float64 projection maximum absolute error **9.87e−5**, passing the unchanged `atol=2e−4, rtol=2e−5` comparison. Tolerances were not weakened.
- All raw artifact bytes remained unchanged during independent analysis. Complete ZIP passed integrity, path, duplicate and symlink checks. No performance metric entered fitting or review.

| Measured quantity | Actual value |
|---|---:|
| Kaggle saved-job wall time | 387.0s (6m27s) |
| Model loading | 47.490s |
| Sum synchronized assessment segments | 53.235s |
| Sum common raw CPU readout segments | 1.049s |
| Peak PyTorch allocated / reserved VRAM | 7.341 / 7.439 GiB |

Segment times exclude installation, downloads, archive/validation/I/O and other overhead; they do not sum to saved-job wall time. Allocator metrics are not whole-device memory measurements.

## Immutable R3 temperatures

[Frozen production artifact](evidence/frozen_temperatures_v1.json), [all33 scales/temperatures including applied float32 values](evidence/layer_scales_temperatures.csv).

SHA256 **`020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c`**. Copied byte-identically from successful output, made read-only locally, and bound by checksum in the prepared development protocol. The artifact records the exact500 IDs, record-tensor hashes, stacked-margin hash, cohort/source/context identities and float64 estimates plus actual float32 divisors. Never round/edit it or refit against downstream outcomes.

For each returned entry, `s_l = sqrt(mean(d_l²))` across500 ×3 common float32 raw margins, reduced in float64; `T_l=max(s_l,1e−6)/max(s_32,1e−6)` and `T_32=1`. The independent scalar `math.fsum` reduction differed by at most **3.20e−14** for scales and **2.13e−14** for temperatures. All positive finite, **zero scale-floor hits**.

| Summary | Minimum | Maximum | Final entry 32 |
|---|---:|---:|---:|
| Scale | 0.07660205 | 25.83323319 | 1.32150821 |
| Temperature | 0.05796563 | 19.54829572 | **1 exactly** |

Intermediate scales are nonmonotonic (for example entry 22≈18.76, entry 23≈11.83); no smoothing or correction was applied. These unlabeled readout scales provide no evidence about correctness or AUROC. Float32 sigmoid saturation/ties remain planned descriptive diagnostics. No anomaly requires a methodological change.

## Durable output and recovery

Private Kaggle version361650788 preserves `math4995-g-reference-v1.zip`, the independent CPU report, logs and raw outputs. Local ignored copy: `outputs/phase31-execution-2026-10-24/gpu-version-361650788/`; complete raw root `raw/math4995-g-reference-v1/`; additional independent analysis in `outputs/phase31-execution-2026-10-24/independent-analysis/`.

The complete archive is **565,536,853 bytes**,1,069 members /595,624,863 uncompressed bytes; SHA256 **`9f02171c523539085e3a16e2eff202c3201a937cd75152fdebbdafa4b141857a`**. It contains every record, twenty chunk archives/sidecars, temperature output, provenance, checkpoints and diagnostics. The browser Output listing showed500 files; archive completeness was independently verified rather than inferred from that listing. Raw tensors/private research questions remain ignored and are not committed.

No recovery was necessary or resumed GPU job exercised. Every saved query/chunk is valid; CPU tests cover checkpoint identity, corruption, atomic commits, sidecar recovery and complete-checkpoint exit without a model. Captured outputs permit restore; a hard VM failure before Kaggle captures `/kaggle/working` can still lose unsaved data. No additional external replication was configured.

## Prepared next milestone — not launched

[Development protocol](development_protocol_v1.json), [separate development runner](../extension_g/development.py), [prepared notebook](MATH4995_kaggle_development500_v1.ipynb), [execution/recovery instructions](DEVELOPMENT_EXECUTION_GUIDE.md). These add development orchestration without changing frozen reference/readout/checkpoint modules or the original authors' code.

Exactly500 already reserved development rows are hash/membership bound; reference/test inputs are rejected. The immutable actual reference temperatures are used for R3. Approved D1/D2 remain: one greedy 128 continuation with frozen examples/prompts/stops, full-answer canonical-reference ROUGE-L F1>0.3 primary; strict alias EM, maximum-alias ROUGE-L and token F1 supplementary. This evaluator and concrete examples are reconstructions; the unavailable historical scoring environment/examples are not claimed recovered.

One answer/label/state cache per query is shared across R0–R3; no per-variant generation or relabeling. Preserve original FP16 score/logits/probabilities alongside common scientific float32 margins/probabilities, IC/naive/top-right/saturation and fixed-temperature provenance. Final returned state is never normalized again; all four final rows/top-right controls are bitwise identical. No scale fitting, performance selection, held-out analysis or test reader is present.

[Development CPU validation](evidence/development_cpu_validation.json) covers all32 exposed debug caches, independent R0/R1/R2/R3 math, original IC/evaluators, answer/label/state identity, corruption rejection, fixed stop/cap validation, explicit GPU gate and mocked complete-checkpoint/no-model behavior. [All500 tokenizer-only preflight](evidence/development_preflight.json): assessment94–199 tokens, answer input≤188, fixed128 new-token budget, three positions, no truncation. No development model outputs exist. Notebook environment is copied from the successful reference environment; notebook source/data/temperature pins and offline fixtures are recorded separately. The local private development input is prepared, **not uploaded**; test data are neither included nor opened.

Estimate next milestone: **one 16 GiB T4; allow8–10 GiB usable VRAM and roughly20–45 minutes saved-job wall time** for500 greedy generations plus assessment and setup/I/O. This is an estimate; generation workload has not been measured on this cohort. Captured ordinary failures attempt a partial ZIP and stop without retry; hard-kill/capture limits remain explicit.

**Operational GO to request separate approval for the 500-development saved run. No authority to launch it now or unseal/run test 2000.** No manual action is currently required. The October 14 primary G question, held-out paired R2−R0 AUROC, fixed test n=2,000, bootstrap/practical margin, labels/positions/aggregation and fallback D/alternative E remain unchanged. Development results must be independently reviewed and the source/analysis lock reaffirmed before any later test authorization.

Notebook source pin: `36702cb48b573bf4c287ac7eafe17c6eeec64489`; [notebook/input preparation receipt](evidence/development_notebook_preparation.json) and [executed CPU clone/restore/partial-archive fixtures](evidence/development_notebook_validation.json). All seven code cells compile and are delivered unexecuted; the environment cell is byte-identical to the successful reference notebook. A local detached clone verified the source/cohort/temperature pins. Synthetic captured-checkpoint restore succeeded, a changed temperature identity was rejected, and the partial-archive fixture retained staging evidence. These CPU fixtures do not establish resumed pretrained GPU execution. The optional nbformat validation library was unavailable locally; direct JSON/structure checks, compilation and executed CPU fixtures were used. [Final integrity receipt](evidence/final_integrity.json) records unchanged archive, temperature, debugging and sealed-test hashes and protected source files.
