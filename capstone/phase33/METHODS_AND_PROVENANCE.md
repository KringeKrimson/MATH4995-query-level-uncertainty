# Phase 3.3 — frozen methods and provenance

24 October 2026, Hong Kong. This document records the already frozen methodology while the single authorized held-out capture runs. Numerical results belong in the accompanying results report after complete integrity checks and local scientific validation. It grants no additional experiment authorization.

**Approved ingestion-only amendment v1.1:** the original saved version361687544 failed before model loading because `str.splitlines()` split literal U+0085 characters inside one valid JSON string. The user explicitly approved splitting only on physical newlines and one recovery submission. Source commit `327dfd84634dbb2d16d290e91fbc9742d097c639` changes only this transport function plus transparent lock metadata. All other 24 locked files, scientific/statistical definitions and input bytes are unchanged; AST comparison verifies every other function in the affected file is unchanged. Original lock is preserved in [ingestion_amendment_v1.1](ingestion_amendment_v1.1/original_code_analysis_lock_v1.json). Amended lock SHA256 `88447d0536b73ce92f0f0c81d4206ca85097e950a6d1d1931908d137c3d119b4`. Recovery notebook committed in `c9f8c31`, SHA256 `b5a0381e1b3fcc96899374810535970f09910713912b0ed1f94371db89415952`; bundle SHA256 `0568e5674af9d2e1f6347526749df30d8e8978f22abca9c5e3a4e6134dfbf098`. Its six later code cells are identical to the original; cell1 changes only three provenance pins. See [failure evidence](FAILED_ATTEMPT_v1.md) and [CPU amendment validation](ingestion_amendment_v1.1/validation.json). The rest of this appendix describes the unchanged scientific protocol and the original preparation identities for historical provenance.

## Question and controls

The October 14 research plan asks whether Internal Confidence's fixed weighted aggregation is robust to intermediate readout normalization and scaling. The primary contrast is full final RMSNorm versus raw readout, R2−R0. The study neither searches for the best readout nor tunes the original method. Conservative fallback D and prompt-robustness alternative E are outside this experiment.

All four variants use one generated answer, one evaluator label, one assessment forward-state cache and the same output-head weights per query. No answer or gold reference is included in the query-level self-assessment. No fine-tuning occurs. Only intermediate readouts differ; the already-normalized final returned state, its logits, margins, probabilities and top-right cell remain shared. This prevents double normalization and provides an exact control.

## Cohort and prior exposure

The pinned official `mandarjoshi/trivia_qa` revision is `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`, configuration `unfiltered.nocontext`. This prospective study uses the official **train** source with explicit approval; it is not a direct reproduction of Table 1. The unchanged exclusion and deduplication graph yielded 84,545 eligible representatives after the previous 32-query debugging exclusion. The full filtering chain is recorded in [Phase 3](../phase3/README.md).

Reservation sorted eligible representatives by SHA256(`MATH4995-G-v1-2026-10-24` + `:` + canonical-question hash), then source ID. The first 500 were reference-only, the next 500 development, and the next 2,000 sealed test. There was no correctness/outcome stratification. The metadata-only [manifest](../phase3/cohort_manifest_v1.json) has zero cross-partition ID, question-hash and declared-component overlap. Prompt examples, previous debugging questions and inspected author records were excluded through the frozen exposure inventory. Text deduplication does not guarantee semantic independence or absence from model pretraining. “Held-out” refers to this study's analysis and decisions.

The 500-reference run fitted R3 scales from assessment states without generated answers or correctness labels. The 500-development run checked implementation and described precision; it did not choose a new readout, threshold, evaluator, sample size or temperature rule. Neither is rerun in Phase 3.3. Test inference uses exactly the 2,000 already reserved rows without replacement, deletion or expansion.

## Backbone, prompts and generation

`microsoft/Phi-3-mini-4k-instruct`, revision `f39ac1d28e925b323eae81227eaba4464caced4e`; native Transformers implementation, FP16, eager attention, evaluation mode, one visible T4 GPU0, batch size one. Kaggle's platform accelerator is T4 x2; VRAM is not pooled and only one GPU is exposed to the scientific process. The isolated runtime is Python 3.11.13, Torch 2.6.0+cu124, Transformers 4.49.0, NumPy 1.26.4, tokenizers 0.21.4, accelerate 1.4.0 and huggingface-hub 0.36.2.

Exact messages, whitespace and tokenizer identity are frozen in [protocol v1](../phase3/protocol_v1.json); full rendered prompts and IDs are retained privately per record. Answer examples are France→Paris and Hamlet→William Shakespeare. Assessment examples are China's capital→Yes and the inaccessible banknote serial number→No. These concrete examples are **reconstructions**: the original concrete examples and complete historical scoring environment remain unavailable.

Greedy generation uses `do_sample=False`, one beam, `max_new_tokens=128`, cache enabled, EOS IDs `[32000,32001,32007]`, pad ID 32000. Decode the complete continuation with special tokens skipped, then `.strip()`. There is no answer extraction, adaptive retry, per-example correction or cap-based exclusion. A length-limit flag requires 128 generated tokens without terminal EOS. Context overflow is a failure, not a reason to truncate or replace a question.

The assessment uses `REFERENCE_POSITION_RECONSTRUCTION_WITH_TWO_EXAMPLES`: remove only the terminal literal ` </Question>` from the current authors' question formatting before the pinned chat template; select the final three prompt positions. This reconstructs the token behavior implied by released/reference matrices. It differs from the audited current API's closing-tag behavior, which left only two suffix tokens for Phi-3. The present test freezes one reconstruction; it does not repeat the earlier dual-mode GSM8K smoke experiment or claim historical prompt recovery.

## Correctness target

The primary target is **canonical-reference ROUGE-L F1 strictly greater than 0.3**, `rouge-score==0.1.2`, no stemmer, no additional normalization, unrounded comparison and full decoded answer. Supplementary diagnostics retain strict official-alias EM, maximum-alias ROUGE-L >0.3 and continuous maximum-alias token F1. They do not replace the primary label. This is the approved reconstructed lexical target, not verified recovery of the historical evaluator and not semantic correctness. Manual interpretation remains separate from all automatic labels.

## States, projection and aggregation

Returned entry 0 is the embedding state; 1–31 are intermediate residual states; 32 is the last returned state after final RMSNorm. Retain all 33 entries at the same final three token positions `[-3,-2,-1]`, yielding a 33×3 readout grid and a 33×1×3×3072 FP16 selected-state cache. YES/NO vocabulary IDs are 3869/1939. The shared two-row output head and pretrained final RMSNorm gamma are exported and checked against the active model.

Scientific projection and sigmoid use CPU Torch float32, one thread, from the fixed FP16 states and head/gamma weights upcast to float32. Let `d=(W_yes−W_no)h`. P(YES) is sigmoid(d), the two-choice probability. It is not the full-vocabulary probability of generating Yes. Original GPU FP16 head logits, two-choice probabilities and IC are retained separately as a precision/reconstruction diagnostic. The common backend does not make the backbone float32.

For nonfinal returned entries only:

| Variant | Readout |
|---|---|
| R0 | Direct head projection of h |
| R1 | Project h / sqrt(mean(h²)+1e−5) |
| R2 | Project gamma × h / sqrt(mean(h²)+1e−5) |
| R3 | Divide the R0 Yes−No margin by the frozen positive layer temperature |

Every variant reuses the R0 final-row margin and probability bit for bit; T32=1. Reference scales are `s_l=sqrt(mean(d_l²))` across 500 reference queries×three positions, with float64 reduction of raw float32 margins. `T_l=max(s_l,1e−6)/max(s_32,1e−6)`. The saved applied float32 temperatures are immutable; no labels or test states enter fitting.

Aggregation uses independent normalized weights proportional to `exp(−(l−32)²)` and `exp(−(j−2)²)`, locality 1, float64 summation. No center/bandwidth tuning occurs. The final row carries about 72.133% of layer weight; the shared top-right cell about 52.037% of total weight. Strong final-row weighting can attenuate intermediate differences without guaranteeing rank or accepted-set invariance. Naive averaging and shared top-right are fixed descriptive controls.

## Locked analysis

Exactly 2,000 test queries; primary `AUROC(R2 IC)−AUROC(R0 IC)`. AUROC gives ties half credit. The percentile 95% interval uses 10,000 paired correctness-class-stratified query bootstrap draws, NumPy PCG64 seed 4995, identical sampled indices for both variants, conditioning on observed class counts. A one-class target yields undefined AUROC, not a replacement cohort.

The practical margin is ±0.01 AUROC (±one percentage point). An interval entirely above +0.01 or below −0.01 supports a material increase or decrease; entirely inside the bounds supports a practically small difference under the frozen criterion. Boundary-touching or overlapping intervals remain unresolved. Zero exclusion is reported separately. Containing zero does not establish equivalence.

Pre-specified secondary diagnostics are descriptive: R1/R3; original FP16 IC; naive and shared top-right AUROC; all 99 cells' discrimination, margin scales, RMS and saturation; R0/R2 and R3 aggregate rank changes; R3 cell ordering/ties; accepted errors and accepted-set churn at top 25% (k=500); generation caps/verbosity and evaluator sensitivity. Coverage ties use ascending SHA256(cohort seed + `:` + source ID), without labels. This batch selection diagnostic does not implement independently calibrated fallback-D thresholds. No secondary winner or new confirmatory comparison is selected.

## Capture, unseal and reproducibility gates

The user explicitly authorized this exact capture, ordered local unseal and locked analysis in Phase 3.3. Historical protocol permission booleans record preparation status and remain unchanged; runtime flags implement the new authorization without editing a scientific lock.

Source commit `1a293cc1d8efb645d5d4d74987db909cc6929718`; notebook preparation committed in `4190a90db2e28774d43cd72a83a6454e4ff99e4b`. [Prepared notebook](../phase32/MATH4995_kaggle_test2000_sealed_v1.ipynb), [execution guide](../phase32/TEST_EXECUTION_GUIDE.md), [frozen runner](../phase32/test_workflow/runner.py), [locked statistics](../phase32/test_workflow/test_statistics.py). New auditing/plotting files in this directory supplement the locked analysis without modifying it.

| Identity | SHA-256 |
|---|---|
| Code/analysis lock | `6efc789d647798b3ef685907b90f4a0eabcf829b5c9c160def6e670e07a7666d` |
| Reference temperatures | `020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c` |
| Cohort manifest | `e11894a0f0433d52598270f53c34192ca5edccc5c5d5485b0dab5c4940a88ce0` |
| Test input | `8dc84395a1e90808583b41ffe6bb34a56547959b4ff35293d4c958780b1a5203` |
| Public encryption key | `88538b1f32b8775b3f6919c1cf3ec375b5e4d1a3e8853b86bcff28e8aad12a13` |
| Prepared notebook | `7144f4df3ee24fa152732a74d82de4e18917dbd48f43f5182b0af82b4b952537` |
| Input source bundle | `525e73c365bdc0d5f4d2b88eb14e0ea6e78c800eb786b87986483016dd2171c5` |

One private Kaggle Save Version→Save & Run All submission, no interactive run. New per-query AES256-GCM keys/nonces encrypt compressed JSON/tensors in memory before atomic durable commits; keys are wrapped by the public RSA3072 OAEP-SHA256 key. Query/run/analysis identities are authenticated. Eighty manifests bind chunks of 25. The private key never leaves protected local storage or enters Git. The private input is necessarily available to the execution provider; output encryption is not provider-confidential computing.

Before unseal: independently validate archive paths/duplicates/CRC, exact membership, all ciphertext hashes and public binding headers, 80 chunks, source/runtime/cohort/key/temperature/analysis identities, privacy, genuine batch GPU provenance and absence of plaintext test outcomes. Only after this gate passes, locally decrypt all records and validate prompts/IDs/generation/evaluators/states/logits/probabilities/readout math/final-row invariance under unchanged tolerances. Complete scientific validation must precede performance analysis. No partial outcomes change settings.

The frozen statistics are replayed independently using pairwise AUROC and a pair-matrix/class-count bootstrap with the same RNG draws. Scientific checks use independent float64 projections, sigmoid and scalar summation, not a new GPU run. Raw encrypted/decrypted records, query-level tables and the key stay ignored and local. Only aggregate evidence, anonymous figures and reports enter the private repository.

## Limits on inference

The study covers one pinned model, one prospective train-source cohort and one reconstructed prompt/generation/evaluator protocol. Lexical labels can reflect reference wording, short-string overlaps, alias breadth and response length. Capped/verbose answers remain included. Operational text deduplication does not eliminate all semantic dependence; the query bootstrap assumes adequate independence and conditions on observed class counts. FP16 state extraction and float32 sigmoid saturation/rounding create numerical ties. R3 changes in probability-cell AUROC can result from tie removal even when margin ordering is unchanged. There is no calibration guarantee, semantic-truth claim, proof of uniquely correct intermediate representations or claim of exact historical reproduction.
