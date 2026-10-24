# Phase 3: reserved cohort and Extension G v1

24 October 2026 (Hong Kong). **CPU preparation PASS; stop before GPU execution.** The current authorization permits reservation, CPU implementation/validation and notebook preparation. It does not authorize reference GPU execution, development/test inference or test unsealing.

## Reservation and seal

The [cohort manifest v1](cohort_manifest_v1.json) reserves **500 reference / 500 development / 2,000 sealed test** questions from the pinned official TriviaQA train source. Deterministic seed `MATH4995-G-v1-2026-10-24`; sort by SHA256(seed + ':' + canonical-question hash), then source ID; take the first 500, next 500 and next 2,000. No outcome stratification or substitutions. This is a prospective controlled train-source experiment, not direct Table 1 reproduction.

The full Phase 2.2 graph was rebuilt using the unchanged complete matcher, pinned train/validation shards and frozen exposure inventory. All filtering counts and the component mapping digest reproduced. Train stages: **87,622 → 87,622 metadata → 87,622 ID-conflict quarantine → 87,378 exact representatives → 87,376 context eligible → 87,295 exact-exposure clean → 86,539 near-exposure clean → 84,547 component representatives → 84,545 after debug32 exclusion**. The reservation uses 3,000 of these; no deduplication threshold or source changed.

[Exact integrity receipt](evidence/reservation_validation.json):

- Exactly 3,000 distinct source IDs, canonical hashes and declared components.
- Zero component/ID/hash intersections between partitions; zero selected components touching prior exposures, prompt examples or debugging queries.
- Source/exposure hashes, both prompt/context eligibility and all Phase 2.2 stage counts verified.
- Cohort manifest SHA256: `e11894a0f0433d52598270f53c34192ca5edccc5c5d5485b0dab5c4940a88ce0`.
- Reference export SHA256: `fee344860e89c323699f4d1b272428b5da76e5e3af892d51289dd38aee2af6f8`.
- Development export SHA256: `b9adfa9b5cf6d3242847411ee64e82aa62375eaec77098d83a3f2958361d84b5`.
- Sealed-test export SHA256: `8dc84395a1e90808583b41ffe6bb34a56547959b4ff35293d4c958780b1a5203`.

The tracked manifest contains IDs, hashes, component/partition assignments and provenance, **no question strings or gold answers**. Raw data stay in ignored `outputs/research-cohort-v1/`, restricted to the local user: reference `reference/questions.jsonl` contains questions and membership metadata only; `sealed/development.jsonl` and `sealed/sealed_test.jsonl` hold source reference metadata without displaying their contents. No prospective model outputs, model correctness labels or scores exist. The seal is a procedural access restriction, not a claim that public TriviaQA references are cryptographic secrets. No development/test content was manually inspected. Do not display, infer on or analyze those records before the corresponding authorization/lock. Any later exposure of a reserved test record requires stopping and versioning a new decision, not silent replacement.

Re-running [reservation code](reserve.py) is idempotent only if byte-identical; mismatched existing files are rejected. Do not change that guard or alter the seed to obtain another cohort. Text controls do not establish complete semantic independence or absence from model pretraining.

## Scientific implementation

[readouts.py](../extension_g/readouts.py) accepts one immutable common selected-state cache, the same active FP16 YES/NO head rows and pretrained final gamma weights, and optional fixed reference temperatures. All scientific projections/margins/sigmoids use **CPU float32, one thread**; attenuation and reference scale reductions use float64. The original FP16 GPU API score/probabilities/logits remain a distinct reproduction/precision branch. No fine-tuning or learning occurs.

| Readout | Entries 0–31 | Returned entry 32 |
|---|---|---|
| R0 | Raw state projected through shared head | Common final raw projection |
| R1 | h / sqrt(mean(h²)+1e−5), then same head | Reuse common final row |
| R2 | Same RMS normalization times pretrained gamma, then same head | Reuse common final row |
| R3 | Common raw margin divided by frozen positive layer temperature | Reuse common final row; T32=1 |

For R3, scales are sqrt(mean(raw float32 margin²)) over **500 reference queries × three positions**, reduced in float64. `T_l=max(s_l,1e−6)/max(s_32,1e−6)`, with final T exactly 1; save float64 estimates and the float32 values used for division. Fitting rejects missing/duplicate IDs, non-reference provenance, extra label fields, nonfinite inputs and incomplete cohorts. Production fitting is only possible after all 500 reference artifacts validate. No research temperatures have been fitted in Phase 3; CPU tests use conspicuously marked synthetic fixture temperatures.

Returned index 0 is the embedding state, indices 1–31 are intermediate residual states, and index 32 is the final returned state after final RMSNorm. All variants retain the exact same final margins/probabilities and top-right P(YES), all 33 returned entries, last three token positions, centers 32/2 and locality 1. Answers/labels are not readout inputs and cannot differ by variant. Future evaluation joins one frozen answer/label to the common query/cache identity. The last returned state has already passed final RMSNorm and is never normalized again.

## CPU evidence and numerical limits

[CPU validation](evidence/cpu_validation.json) passes **12 groups**: independent raw/RMS/gamma mathematical references; immutable state/position/answer-label identity on all 32 exposed caches; all-four final-row invariance; original attenuation and independent IC reconstruction; reference-only scale fitting and floor; exact-arithmetic rank preservation and sigmoid ties; finite/dimension/temperature rejection; real cached record validation and label/position corruption rejection; atomic query serialization, immutable chunks and sidecar recovery; restore/corruption checks; no-generation prefill equivalence on a tiny randomly initialized CPU Phi model; explicit GPU gate, source mismatch rejection and complete checkpoint exit without pretrained loading.

The independent mathematical reference uses float64 operations and `math.fsum`, without sharing scientific projection code. Predetermined comparison is `abs(error) <= 2e−4 + 2e−5*abs(reference)`; no assertions or tolerances were relaxed. Maximum debug32 margin differences versus float64 were R0 **2.586×10⁻⁴**, R1/R2 **3.378×10⁻⁵**; combined absolute/relative checks pass. Final-row equality across scientific variants is **bitwise**, not tolerance-based.

Scientific R0 IC differs from the original saved FP16 IC by at most **0.002912** on exposed debug32 states. This is an explicit precision diagnostic, not exact original-dtype parity or a new performance comparison. No G AUROC, winner selection or research-outcome analysis was performed. Positive fixed temperatures preserve each cell's query ordering in exact arithmetic; float32 division/sigmoid can create or remove ties through rounding/saturation, so empirical ranks must be measured rather than assumed invariant. The pinned gamma is nonconstant (68 distinct FP16 values, range 0.265625–1.90625).

The [500-reference tokenizer preflight](evidence/reference_preflight.json) passes: assessment length **94–207** tokens, three final positions checked, unchanged two examples, correct YES/NO IDs, no context truncation and no reference gold fields. CPU scientific validation runs in the recorded local environment; the actual pinned Linux/T4 reference job, its GPU failure recovery and measured runtime/memory remain unexecuted. Full identities/versions are saved rather than claiming cross-hardware bitwise equivalence.

## First research GPU milestone: prepared, not launched

The [Kaggle reference notebook](MATH4995_kaggle_reference500_v1.ipynb) is described in the [execution/recovery guide](REFERENCE_EXECUTION_GUIDE.md). It uses the existing validated Python 3.11.13 / Torch 2.6.0+cu124 / Transformers 4.49.0 / FP16 eager stack and exposes only GPU 0 on Kaggle's T4 x2 configuration. No GPU memory pooling is assumed.

**Assessment-prefill only is appropriate:** the frozen assessment prompt depends on the question and fixed examples, not a generated answer or correctness target. It calls the unchanged original scorer, captures the same selected states/readouts, and computes common float32 raw margins on CPU. The tiny CPU test verifies assessment output and model weights are identical with/without a preceding generation call. This justifies omitting generation for unlabeled reference fitting; it does not remove the approved 128-token generation/evaluator policy for future development/test data.

Per query: full assessment messages/text/IDs/tokens/selected positions, original FP16 states/logits/PYES/IC/attenuation, raw float32 logits/margins, tensor hashes and synchronized timing/peak memory. Per run: fixed source/model/tokenizer/context/package provenance, exact reference membership, 20 bounded chunks of 25, progress, independently checked scale statistics and frozen temperature candidate, compact CPU report. Norm/head weights are copied from the pinned cache and verified against the actual active head. No research gold aliases, research model answers/correctness labels or raw dev/test input are supplied to Kaggle; prior exposed debugging data in the source history remain distinct.

Expected resource envelope: **one 16 GiB T4**, allow **8–10 GiB usable VRAM**, **10–25 minutes saved-job wall time**, with download/setup/I/O uncertainty. Extrapolating only old scoring segments gives about 55 seconds for 500 questions, but this omits setup, changing prompt lengths, validation, model loading and checkpoint I/O. No measured 500-query runtime or GPU PASS is claimed. Expect below roughly 1 GiB saved output including raw records and compressed chunk/final archives; actual sizes are recorded.

**GO for the first 500-reference-only saved GPU job once separately approved. NO-GO to launch it now**, run development/test inference or unseal outcomes. No account/license action is currently known to be required. Source/reference inputs have been prepared locally; no new Kaggle upload or job was launched. After execution approval the agent can perform the private input upload, notebook setup, saved run and independent download audit, asking only for a real authentication/permission blocker.

## Statistical lock

[Protocol v1](protocol_v1.json) preserves the October 14 question and Phase 2.1's exact analysis definitions: primary held-out paired **AUROC(R2 IC)−AUROC(R0 IC)** on fixed n=2,000, 95% interval from **10,000 paired correctness-class-stratified query percentile bootstrap replicates, NumPy PCG64 seed 4995**, shared indices across variants, practical margin ±0.01 AUROC. Report excluding zero separately from practical relevance; boundary overlap is unresolved. A one-class test yields undefined AUROC and no replacement cohort. Residual dependence and conditioning on observed class counts remain limitations.

Secondary, descriptive only: R1/R3, naive averaging, cellwise AUROC, rank/margin/RMS/saturation, accepted-answer error at top 25% (k=500), and R0/R2 accepted-set churn `1−intersection/500`; ties use ascending SHA256(cohort_seed + ':' + source ID), without labels. No secondary winner selection or confirmatory p-value, alpha/center tuning, outcome-driven evaluator switch, sample-size expansion or fallback-D threshold fitting. Reference-only temperatures and the source/analysis lock must precede any test unsealing.
