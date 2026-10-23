# Phase 2.2: approved debugging protocol v2.0

24 October 2026. User decisions: **D1 and D2 approved; D3 conditional on clean train capacity.** Exactly one new 32-query pretrained Kaggle debugging job is authorized after CPU PASS. No research cohort reservation/unsealing, full reproduction or Extension G implementation is authorized.

The [runtime config](../triviaqa_v2/protocol.json) implements the accepted Phase 2.1 v0.1 policies. The earlier proposal and twenty-query runtime/data/outputs remain unchanged. This new version uses the separate `capstone/triviaqa_v2/` pipeline.

- Primary correctness: verbatim canonical reference, `rouge-score==0.1.2`, `rougeL` F1, no stemming or extra normalization, full decoded continuation, strict unrounded **>0.3**. This is a reconstructed evaluator, not the recovered historical procedure.
- Supplementary: whole-answer original/normalized alias EM; maximum canonical/original/normalized-alias ROUGE-L F1 under the same threshold; continuous max-alias official-style token F1. Token F1 has no new binary threshold or accuracy definition.
- Generation: unchanged authors' short-answer prompt and fixed France/Paris, Hamlet/Shakespeare examples; greedy, one beam, cache on, batch one, **128 new tokens**, stop IDs `[32000,32001,32007]`, padding 32000, no input truncation, no adaptive retries/extraction/corrections. Empty answers are negative; capped rows are retained with explicit stop reason.
- Assessment: unchanged China/Yes, private-banknote/No examples and system prompt; reference-position reconstruction removes only terminal literal ` </Question>`. The original tested `legacy.prompts` and `legacy.score` functions are reused directly. Selected positions remain `[-3,-2,-1]`, Yes/No 3869/1939, all 33 returned entries, final/final centers, locality 1. No R1/R2/R3 code exists here.
- Model: pinned Phi-3-mini-4k-instruct `f39ac1d28e925b323eae81227eaba4464caced4e`, FP16/eager, same isolated Python 3.11 / PyTorch 2.6.0+cu124 / Transformers 4.49.0 stack; one visible T4, one model load. Exact package/source identities are checked and saved.
- Validation: original IC/weights/probability reconstruction and tensor dimensions; source/prompt/alias/evaluator identity; corruption rejection; stop/length contract; cross-CPU RMS diagnostics against FP64 (`rtol=1e-6`, `atol=1e-7`), original saved-logit probability tolerance 0.001 and IC tolerance 1e-12. Local RMS replay is used only in an in-memory validation copy; saved data are unchanged.
- Checkpoints: each complete question is validated, tensor-hashed and archived. Identity mismatches or corrupt records stop. Completed records are never regenerated. A complete checkpoint loads no model. Any operational interruption requires review before another saved GPU job; this authorization does not permit an automatic second job.

## CPU feasibility result

The [audit receipt](evidence/train_capacity.json) pins the train/validation shard hashes and the 64-file historical exposure inventory. The complete graph uses canonical texts from **both pinned train and validation** plus all exposures, retaining the Phase 2.1 exact-ID/text, word Jaccard ≥0.8 with length ratio ≥0.8, and character-5-gram Jaccard ≥0.85 rules. Source-ID conflicts include differing questions or canonical/alias metadata and are quarantined. There were none.

| Stage | Train | Validation |
|---|---:|---:|
| Source / metadata eligible | 87,622 | 11,313 |
| After conflicting-ID quarantine | 87,622 | 11,313 |
| After exact ID/text deduplication | 87,378 | 11,310 |
| After tokenizer-only prompt/context eligibility | 87,376 | 11,310 |
| After exact exposure exclusions | 87,295 | 1,355 |
| After excluding near components touching exposures | 86,539 | 1,346 |
| One representative per clean component | 84,547 | 1,346 |
| After excluding the new debug32 components | **84,545** | 32 selected solely as permanent debugging data |

The two train context exclusions are recorded by reason in the receipt; no candidate model answers/confidences were accessed. One deterministic, exact prefix-index matcher avoids approximate search; exhaustive fixture tests verify retrieval completeness. Graph universe: 113,553 canonical texts, 3,733 qualifying word edges and 819 qualifying character edges, with connected components spanning both edge types. This conservative graph universe must be retained when later reproducing the capacity/exclusion audit.

The 32 eligible validation representatives were chosen by the frozen independent debug seed, with no correctness stratification or outcome access. Their IDs/hashes/components are in the [permanent debug ledger](../triviaqa_v2/data/cohort_manifest.json). They remove two additional train components. **No 500/500/2,000 partition or research sample has been created.** Capacity passes D3's feasibility condition; later reservation still requires separate authorization and final verification of the exposure ledger.

The scientific question and October 14 G definitions remain unchanged: common states/positions/answers/labels/aggregation, final returned entry unchanged, held-out R2−R0 primary. These are future controls, not computations performed by this debugging pipeline.

## Execution status

All fifteen CPU validation groups passed; the [receipt](evidence/cpu_validation.json) alone does not claim a new pretrained GPU PASS. The subsequent single saved run, Kaggle version **361559028**, completed and passed independent validation; see the [actual Phase 2.2 results and decision report](REPORT_v2.0.md). The preparation receipt retains its original pre-run status as historical evidence. The previous Colab workflow and authors' source are untouched.
