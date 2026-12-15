# Phase 2.2 decision report v2.0

24 October 2026, Hong Kong. **The one authorized fresh 32-query pretrained Kaggle experiment completed and passed the frozen checks and independent CPU audit.** Train-source capacity passes D3. No research cohort has been reserved, no full reproduction launched and no Extension G readout implemented. This is a debugging milestone, not evidence that IC improves discrimination or that Table 1 has been reproduced.

## Approved implementation and execution

[Approved protocol v2.0](APPROVED_PROTOCOL_v2.0.md) implements D1/D2 in the separate `capstone/triviaqa_v2/` pipeline. The original twenty-query pipeline, artifacts, authors' source, October 14 research definitions and Colab fallback remain unchanged. All 84 prior downloaded pilot files and its original archive match the Phase 2.1 fingerprints.

- **D1:** canonical-reference ROUGE-L F1 strictly **>0.3**, `rouge-score==0.1.2`, no stemming, full decoded continuation. This reconstructs a paper-aligned lexical target; the historical evaluator has not been recovered. Alias EM, maximum-alias ROUGE-L and continuous max-alias token F1 remain supplementary.
- **D2:** fixed **128** new tokens, greedy, one beam, batch one, unchanged prompts/examples and stop IDs `[32000,32001,32007]`. No adaptive retries, answer extraction, correction or removal of unsuccessful rows.
- Assessment retains the declared two-example **reference-position reconstruction**, removing only the terminal literal ` </Question>` and selecting the final three positions. The concrete examples are newly declared protocol choices; the original examples and complete historical scoring environment remain unavailable. This is not the current two-suffix-token API mode. No new comparison between modes is claimed here.
- The tested original prompt/scoring functions are reused directly. Yes/No IDs 3869/1939; 33 returned states; final-layer/final-token centers; locality 1; original FP16 output-head/softmax computation and attenuation. The final returned state is preserved without additional normalization. No centers, prompts or thresholds were selected using these outcomes.

Execution source: `dfad7f3f48b84d7ce5cc1ecb94c271b5c58e58d0`; uploadable notebook pinned in `5b2de41`. Model: Phi-3-mini-4k-instruct, revision `f39ac1d28e925b323eae81227eaba4464caced4e`, FP16/eager. Python 3.11.13, Torch 2.6.0+cu124, Transformers 4.49.0, NumPy 1.26.4, ROUGE 0.1.2, NLTK 3.10.4. Saved package and evaluator-source identities were independently checked.

Private [Kaggle version 361559028](https://www.kaggle.com/code/sushobhanrai/math4995-phi-triviaqa-debug32-v2?scriptVersionId=361559028), version 1 of 1, ran through **Save Version → Save & Run All**. There was one model allocation on one visible Tesla T4 (`CUDA_VISIBLE_DEVICES=0`), despite Kaggle provisioning T4 x2. No interactive cells or second GPU job were run. The private source bundle upload was explicitly approved by the user and both dataset/notebook privacy were verified.

## Actual debugging results

| Evaluator | Positive / 32 | Accuracy | 95% Wilson interval |
|---|---:|---:|---:|
| Primary canonical ROUGE-L F1 >0.3 | 8 | **25.0%** | 13.3–42.1% |
| Strict official-alias EM | 4 | 12.5% | 5.0–28.1% |
| Maximum-alias ROUGE-L F1 >0.3 | 8 | 25.0% | 13.3–42.1% |

Mean continuous max-alias token F1: **0.25863**. It has no approved binary threshold, so no token-F1 “accuracy” is invented. Canonical and maximum-alias ROUGE yield identical binary labels here. Four primary/EM disagreements are reviewed in the [qualitative audit](EVALUATION_AND_GENERATION_REVIEW_v2.0.md); all automatic labels remain frozen.

| Baseline score | Exploratory primary-label AUROC | 95% percentile interval |
|---|---:|---:|
| Top-right P(YES) | 0.3984 | 0.1484–0.6563 |
| Naive average P(YES) | 0.4688 | 0.2083–0.7292 |
| Original IC | **0.3958** | **0.1406–0.6563** |

The paired IC minus top-right estimate is −0.00260, with interval −0.05996 to +0.04167. These are 2,000 paired correctness-class-stratified query bootstrap replicates, seed 4995, conditioning on the observed 8 positive/24 negative counts. They are small-sample, debugging-only diagnostics, not confirmatory evidence, a precision guarantee or semantic-truth estimates. The low point estimates are retained; there is no score inversion, variant selection or outcome-driven protocol adjustment. Supplementary-evaluator AUROCs/intervals and every row are in the [independent audit](evidence/independent_audit.json) and [comparison table](evidence/comparison.csv).

Generation produced **728 tokens**, including EOS when present: min 3, median 11.5, mean 22.75, max **118**. All 32 stopped on an approved EOS; **0 empty answers and 0 cap hits**. Three responses exceeded 64 tokens (109, 114, 118). This is a fresh cohort, so it does not establish the causal effect of increasing the old cap. Zero hits in 32 also does not certify negligible population truncation: under an independent common-rate binomial model the one-sided 95% upper cap-rate bound is 8.94%.

Runtime: **309.2 seconds saved-job wall time**; model loading 33.72 s; synchronized generation 28.18 s and scoring 3.50 s. The latter 31.68 s excludes setup, loading, archive/checkpoint I/O and notebook conversion. Peak PyTorch allocation **7.272 GiB**, reservation **7.309 GiB** on one T4; these allocator measurements are not total device usage.

## Independent validation and preserved evidence

All fifteen pre-execution CPU validation groups passed, including exact prompt/token plans, tiny randomly initialized CPU model parity with unchanged authors' IC, strict evaluator boundaries, complete near-duplicate retrieval fixtures, source/cohort identity, checkpoint corruption rejection and complete-checkpoint exit without loading a model. These tests alone did not establish pretrained success; the downloaded run now supplies that evidence.

The actual-output audit checked all 32 source rows/aliases, rendered prompts, answer IDs/decoding, stop policy, evaluator labels, selected token positions, 33×3 probability matrices, 33×1×3×3072 selected states, 33×3×2 logits, raw margins, precision, weight normalization, context weights, package/source hashes, clean pinned checkout and one model session. Independent LCS/token-overlap calculations and a separate rank-based AUROC reproduced the saved evaluations. Recomputed bootstrap summaries equal the saved analysis. Maximum original IC reconstruction error is **5.56×10⁻¹⁷**; saved-logit CPU softmax error is **zero**; RMS-summary relative error against FP64 is **2.29×10⁻⁷**, within the frozen tolerance. Raw downloaded files remained unchanged.

A separate exploratory CPU multiplication of the saved raw states by the saved two head rows showed cross-kernel FP16 differences. Two extra trial assertions (all probabilities within 0.001 of GPU and all logits within one FP16 neighbor of exact-dot rounding) failed: one of 3,168 probability cells differed by **0.00390625**, and six near-zero logits exceeded the one-neighbor trial. Their absolute deviations from FP64 dot products are below 10⁻⁵ for those six entries. Reconstructed IC still differed by at most 5.56×10⁻¹⁷. These were not frozen acceptance criteria: the existing 0.001 check applies to **softmax of saved GPU logits**, which passes exactly, not a different matrix multiplication. No tolerance or saved value was changed; cross-device projection exactness is not claimed. Full exceptions are retained in [supplemental diagnostics](evidence/supplemental_validation.json). This is raw-R0 verification only; no normalized readout was computed.

Saved Kaggle output and the locally downloaded, integrity-checked archive preserve full questions/references/aliases, both prompts and their IDs, complete generated continuations, all evaluator values, three scores, full selected-state/readout matrices, weights/centers, RMS storage diagnostics, source snapshots, runtime/model/tokenizer configurations, compact head/norm weights and per-question checkpoints. The archive has **123 files**, 18,425,880 bytes; SHA-256 `d569d61cbce6638e5a0a3fede08e07c8a2528c1219b336317c5eae939d12c554`. The [run receipt](evidence/gpu_run_receipt.json) binds the saved version, source, notebook and download. Large tensors stay in ignored local outputs and private Kaggle output; compact receipts/tables are committed.

## Train-source feasibility and leakage control

The CPU audit used the pinned official train and validation shards, the frozen 64-file prior exposure inventory, earlier debugging data and prompt examples. It did not access candidate model answers/confidence/outcomes or reserve prospective research examples. Canonical references/aliases were inspected programmatically as metadata, not model correctness outcomes.

| Filtering stage | Train representatives/rows | Validation representatives/rows |
|---|---:|---:|
| Official source | 87,622 | 11,313 |
| Metadata eligible | 87,622 | 11,313 |
| After conflicting-ID quarantine | 87,622 | 11,313 |
| Exact ID/canonical-text deduplication | 87,378 | 11,310 |
| Tokenizer-only context eligibility | 87,376 | 11,310 |
| Exact prior-exposure exclusions | 87,295 | 1,355 |
| Exclude near components touching prior exposures | 86,539 | 1,346 |
| One representative per clean component | 84,547 | 1,346 |
| After new debug32 component exclusion | **84,545** | 32 permanently debugging-only selected |

There were zero conflicting IDs. Retain the frozen universe of **113,553 canonical texts** spanning both splits and exposures, including ineligible nodes so they cannot break transitive leakage paths. Edges are exact-ID/text or word-set Jaccard ≥0.8 **and** canonical-character-length ratio ≥0.8, or character-5-gram Jaccard ≥0.85; strings shorter than five use exact matching only. Numbers/negation are retained. Quarantine whole exposure-connected components; use one deterministic representative per clean component. The exact prefix matcher was checked against exhaustive fixtures, with no approximate retrieval. All 32 new queries were selected from eligible validation components by an independent fixed seed without outcome stratification and remove two additional train components.

See [capacity receipt](evidence/train_capacity.json) and the [debug exclusion manifest](../triviaqa_v2/data/cohort_manifest.json). The capacity condition is satisfied with substantial headroom; this establishes text-exclusion feasibility, not an absence of unknown model-pretraining contamination or population representativeness. Future reservation must reverify the same source/exposure hashes, append any new exposures, retain the same graph rules and assign entire clean components to exactly one partition. Do not silently change the graph universe or choose methods/settings using prospective test outputs. Train-source analysis will be a **new controlled experiment**, not a direct Table 1 reproduction.

## Decision and next milestone

**GO for proposing the separately authorized, label-blind reservation of the 500/500/2,000 cohort under the approved lexical target. NO-GO for launching 3,000-query inference, claiming direct Table 1 reproduction or starting G now.** The operational checks and train-capacity gate pass. Remaining limitations are evaluator/annotation noise, generation verbosity despite a short-answer prompt, small debugging-sample uncertainty and unavailable historical details; none is silently “fixed.” D1/D2 remain the approved policies. If the desired target changes to semantic correctness or extracted short answers, that is a new decision requiring versioning before reservation.

The next action requires separate authorization: freeze the prospective train cohort and analysis manifest without model outcomes, then prepare/test the agreed common-float32 R0–R3 readouts and sealing controls on debugging/synthetic data. Preserve identical model states, positions, generated answers, labels and attenuation across variants, and the original final returned state. The October 14 primary question remains whether IC's weighted aggregation is robust to intermediate normalization/scaling; held-out R2−R0 remains primary, with D fallback and E secondary.

After those CPU gates and separate execution approval, the next GPU milestone should be **baseline generation/state extraction for the 500 unlabeled reference queries**, with durable chunk checkpoints, before development and sealed-test evaluation. At this pilot's observed core rate it projects to about **8.3 minutes** of generation+scoring; provision **20–45 minutes on one 16 GiB T4** for setup, loading and durable I/O, with substantial workload uncertainty. The 3,000-query core projection is about **49.5 minutes**; a preliminary operational allowance remains **1–3 T4 hours**, excluding unmeasured G replay. The small runner rewrites a whole archive each question and must not simply be scaled to 3,000. This report authorizes no additional run or reservation.
