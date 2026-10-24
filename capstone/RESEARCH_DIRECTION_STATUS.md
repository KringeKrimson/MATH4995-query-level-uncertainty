# Research direction and implementation boundary

Research authority checked22 October2026; latest execution authority/status updated24 October2026, Hong Kong. **Phase3.2 is the current instruction:** it authorizes one development500 saved GPU experiment, independent exploratory analysis, and conditional preparation of a sealed final-test workflow. The development run genuinely passed. Test2000 execution and unsealing remain unauthorized. The October14 G/D/E definitions, frozen reference temperatures and held-out R2−R0 primary contrast remain unchanged. Earlier milestone sections preserve their historical scope; current status is the Phase3.2 section at the end.

## Latest authoritative material found

| Source | Date / provenance | Status |
|---|---|---|
| Phase3.2 instruction in this chat |24 October2026| Authorizes one development500 saved GPU experiment and exploratory review, then final-test workflow preparation only; no test GPU execution/unsealing |
| Phase3.1 instruction in this chat |24 October2026| Authorizes reference500 saved GPU extraction, independent audit/frozen temperatures and subsequent development preparation only; no development/test GPU execution or test unsealing |
| Phase 3 instruction in this chat | 24 October 2026 | Authorizes 500/500/2,000 train-cohort reservation, CPU G implementation and reference notebook preparation; explicitly no GPU execution or test unsealing |
| Phase 2.2 instruction in this chat | 24 October 2026 | D1 reconstructed canonical ROUGE-L F1 >0.3 and D2 fixed 128-token greedy approved; D3 clean train capacity conditional. One debug32 saved GPU job authorized; no research reservation or G implementation |
| Phase 2.1 instruction in this chat | 24 October 2026 | CPU evaluation audit and freeze proposal; no new GPU inference, pilot modification or G implementation |
| Earlier pilot instruction in this chat | 23–24 October 2026 | Authorizes protocol audit and one twenty-query pretrained debugging pilot; no 3,000-query or G launch |
| Earlier user request, “Autonomous Kaggle Execution and Reproduction Progress” | 23 October 2026 | Confirms G/D/E; authorizes the ten-query GPU smoke, followed by baseline-pilot preparation; no full 3,000-query study or G launch |
| Earlier research-preservation instruction in this chat | 22 October 2026 | Confirms G primary, D conservative fallback, E secondary; authorizes execution preparation only |
| `/Users/sushobhanrai/Documents/ChatGPT/MATH4995/RESEARCH_DIRECTIONS_EXPANDED.md` | Explicit research cutoff 14 October 2026; file modification 14 October 16:31:42 +08:00 | Latest detailed research design found; explicitly supersedes the earlier B/A recommendation |
| `/Users/sushobhanrai/Documents/ChatGPT/MATH4995/RESEARCH_EXTENSION_EVALUATION.md` | Research date 14 October; file modification 15:54:29 +08:00 | Earlier B-primary/A-fallback evaluation; superseded by the expanded report |
| `/Users/sushobhanrai/Documents/ChatGPT/MATH4995/REPRODUCIBILITY_AUDIT.md` | Audit 13 October 2026 | Later than Phase 1.5: reports CPU replay of 27 IC-related and 45 conventional-baseline per-dataset AUROCs, without verifying original generation/labeling or GPU inference |
| `capstone/PHASE1_REPORT.md`, `capstone/PHASE15_REPORT.md` | Implementation work 8 October 2026 | CPU-validated smoke-test plumbing; not the later research specification |
| Private GitHub repository after fetch | Only branch `codex/phase1-environment`, tip `2659a01` dated 8 October before this change | No newer remote research decision or implementation was found |

The local workspace planning files, output notes/reports, implementation files and fetched private-repository branches were inspected. No later Extension G decision was found in those sources. This is a bounded search of the accessible workspace/repository, not a claim about unshared mentor discussions or external documents. File times corroborate the order; the expanded report's explicit supersession and the current user's instruction establish authority.

A byte-identical copy of the latest detailed plan is preserved at `capstone/research/2026-10-14_RESEARCH_DIRECTIONS_EXPANDED.md`; its hash and original path/date are recorded in `capstone/checks/research_direction_provenance.json`. This copy adds the previously untracked parent-workspace plan to the capstone repository without rewriting its scientific definitions.

## Confirmed definitions and controls

- **Primary G:** controlled analysis of normalization and scale in intermediate IC readouts, not a claim to invent normalization or recover true knowledge.
- **R0:** raw direct output-head projection of returned entries.
- **R1:** scalar RMS-only normalization on nonfinal entries.
- **R2:** existing full final RMSNorm on nonfinal entries, including learned channel gains; primary comparison is R2 versus R0.
- **R3:** fixed positive layer temperatures computed without labels from the reference partition. `s_l = sqrt(mean(d^2))`, `T_l = max(s_l,1e-6)/max(s_L,1e-6)`, with `T_L=1`; no temperature search against labels.
- **Final returned state unchanged in all four variants.** It already passed final RMSNorm. No double normalization; top-right P(YES) is an invariant control across readouts for a fixed prompt/state cache.
- **Scientific study:** pinned Phi–TriviaQA; 3,000 fresh, deduplicated, prospectively reserved queries; 500 unlabeled reference / 500 development / 2,000 sealed test. Preserve official aliases, one frozen answer-generation/labeling procedure and fixed answers/labels across variants.
- **Self-assessment:** freeze the eventual baseline prompt and two examples, YES/NO IDs and the same last three positions. Keep final-token/final-layer center and locality 1; no center/bandwidth tuning.
- **Arithmetic:** use one stable float32 projection/sigmoid definition for the scientific R0–R3 comparison; separately retain original-dtype reproduction readouts. This is not permission to change the present FP16 smoke computation.
- **Primary outcome:** paired held-out AUROC difference, R2 minus R0, with a 95% interval and a one-percentage-point practical margin; changes in either direction are relevant. Do not choose the best variant after seeing test results.
- **Fallback D:** selective prediction with independent threshold construction/calibration and sealed evaluation, as fully specified in the copied plan; not a PRR repair or threshold fitting on test labels.
- **Secondary E:** prompt/suffix robustness, ranked second in the expanded report but not chosen as the low-compute fallback. The present two-mode extractor diagnostic is not the proposed E experiment.

## Differences from Phase 1.5 and present scope

| Present smoke test | Future baseline / G study |
|---|---|
| Ten already used/debugged GSM8K questions | Fresh held-out TriviaQA cohort |
| Two self-assessment prompt serializations; no examples | One frozen verified baseline prompt, two examples |
| Original-dtype raw readout only | R0–R3 under common float32 readout controls after baseline verification |
| 2 or 3 selected tokens according to mode | One fixed scientific 3-token window |
| Existing authors' GSM8K labels as provenance | Frozen, specified TriviaQA answers/aliases/labels |
| Checks and score differences; no inference about accuracy | Predeclared paired research evaluation |

The two smoke modes have different prompt contexts; G fixes hidden states across its readout variants. They must not be pooled as if they were G variants. GSM8K smoke questions must not enter the future confirmation cohort. Original probability grids cannot recover state norms or normalized margins, so the existing selected hidden states/logits are retained. The Kaggle output additionally copies the pinned final RMSNorm weights, epsilon, relevant YES/NO head rows, model/tokenizer config, source files and runtime versions. These permit later authorized replay at the saved positions without altering the current computation. No RMS-only/full-norm readout, temperatures, normalized margins or G statistics are implemented or evaluated here.

## Current milestone

Saved-score reproduction has additional positive CPU evidence in the October 13 audit. The direct ten-query/twenty-mode pretrained Phi-3 pipeline now has **GPU_SMOKE_PASS**, independently verified from downloaded Kaggle version 361482198 artifacts on 23 October. See `kaggle/GPU_SMOKE_REPORT_2026-10-23.md`. The separate twenty-query Phi–TriviaQA debugging pilot also completed once on 23 October, Kaggle version **361508749**, with downloaded artifacts independently audited PASS. See [actual pilot results](triviaqa/PILOT_REPORT_2026-10-23.md): strict official-alias accuracy 6/20, separate ROUGE proxies 10/20. Newly declared concrete examples and the strict labeling policy remain explicit reconstruction choices, not recovered historical settings. All twenty queries remain debug-only. Phase 2.1 completed that CPU review; subsequent D1/D2 approval and CPU capacity verification are recorded below. Table 1 reproduction, future sealed partitions and G remain unexecuted; the separate authorized debug32 job has completed and passed independent audit, as recorded below.

Phase 2.1 CPU review is complete: see [evaluation and freeze proposal v0.1](phase21/README.md). Phase 2.2 subsequently approved D1/D2 and the conditional train-source change. The [approved protocol v2.0](phase22/APPROVED_PROTOCOL_v2.0.md) records the unchanged prompts/examples/reference-position extraction and the explicitly reconstructed evaluator. All fifteen CPU validation groups passed. The CPU-only complete deduplication graph leaves **84,545** eligible train representatives after prior exposures and the permanently excluded new debugging cohort; this satisfies the 3,000-capacity condition without reserving a research cohort or accessing candidate model outputs. The train-source study is a new controlled experiment, not a direct Table 1 reproduction.

Exactly one 32-query Kaggle saved job (version **361559028**, source `dfad7f3`) completed and passed the frozen checks and independent CPU audit. Primary canonical ROUGE accuracy **8/32 (25%)**; strict EM **4/32**; maximum-alias ROUGE **8/32**. Original IC AUROC **0.3958**, exploratory 95% interval **0.1406–0.6563**. No cap hits; 309.2 seconds saved-job wall time; 7.272 GiB peak PyTorch allocation on one T4. See [Phase 2.2 decision report](phase22/REPORT_v2.0.md) and [qualitative evaluator/generation review](phase22/EVALUATION_AND_GENERATION_REVIEW_v2.0.md). Lexical label noise and verbosity remain explicit limitations; no outcomes were corrected. Extra CPU raw-head reprojection diagnostics show small cross-kernel FP16 differences and do not change the original saved scores or frozen tolerances.

The operational/capacity gates support proposing a separately authorized, label-blind train-cohort reservation under the approved lexical target. No interactive pretrained run, full reproduction, 500/500/2,000 reservation or Extension G computation has been performed. The old20 artifacts, authors' source and original Colab fallback remain unchanged. The low debugging AUROC provides no evidence of a discrimination advantage and does not trigger a score flip or outcome-driven change. All October 14 R0–R3 controls and the held-out R2−R0 primary question remain fixed.

## Phase 3: latest implementation state

[Phase 3 report](phase3/README.md) supersedes the earlier permission boundary above: the user has now authorized reservation and CPU implementation. Exactly **500 unlabeled reference / 500 development / 2,000 sealed test** queries are prospectively reserved under the predeclared seed and frozen Phase 2.2 graph. Every previous filtering count reproduced; 3,000 unique IDs/hashes/components, zero partition/exposure/debug intersections. The tracked manifest contains metadata only; raw development/test rows remain in ignored local sealed files. No prospective model outputs or correctness labels exist or have been inspected.

Common CPU-float32 R0–R3 readouts are implemented and pass twelve validation groups on synthetic and exposed debug32 caches. Final returned margins/probabilities and top-right are identical across variants; original FP16 reproduction readouts remain separate. Synthetic fixture temperatures are not research estimates. No actual reference temperatures have been fitted. The primary R2−R0 paired AUROC, fixed 2,000 test, 10,000 paired stratified PCG64 bootstrap draws, 95% interval and ±1-percentage-point practical margin remain locked; secondary diagnostics remain descriptive. D and E are unchanged.

The first research notebook is **assessment-prefill only for 500 unlabeled reference queries**, with no generation or correctness evaluation. It reuses the frozen prompt/extractor/model, one T4 FP16 model, common CPU raw margins and 25-query chunk checkpoints. Tokenizer-only preflight covers all 500 (94–207 assessment tokens). **Preparation GO; execution requires the next approval.** No new pretrained GPU run, development/test inference or test unsealing occurred in Phase 3. Source pin, input hashes and notebook validation are in [preparation evidence](phase3/evidence/notebook_preparation.json).

## Phase3.1: latest actual execution and remaining boundary

[Actual reference500 report](phase31/README.md): successful private Kaggle saved version**361650788**, source771d888, exactly500 reserved label-free questions /20 intact chunks, one T4/model allocation, no retry. Assessment-prefill only: no generated answer, correctness label or downstream performance metric entered fitting. Wall387s; peak PyTorch allocated7.341GiB. All token/state/logit/provenance/chunk checks and independent scalar IC/scale/temperature reconstruction passed without changing tolerances or raw outputs.

[Actual immutable R3 temperatures](phase31/evidence/frozen_temperatures_v1.json), SHA256 `020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c`: all positive finite, finalT32=1, zero scale-floor hits. Production reference fitting is now complete; earlier statements about synthetic-only temperatures describe Phase3 preparation. The full33-entry table is in [the scale/temperature CSV](phase31/evidence/layer_scales_temperatures.csv). No unlabeled scale statistics are treated as accuracy/AUROC evidence.

[Prepared development500 workflow](phase31/DEVELOPMENT_EXECUTION_GUIDE.md) adds a separate hash-bound development runner and notebook, frozen actual temperatures, approved D1/D2 and one shared answer/label/state cache acrossR0–R3. CPU validation uses exposed debugging caches and tokenizer-only checks of reserved development rows; no development model outcomes exist. Final state is retained unchanged, labels/positions/aggregation are fixed, R3 cannot refit, and test2000 is neither included nor opened. **GO to request development-only execution approval; do not launch it yet.** Statistical lock, primaryG, fallbackD and alternativeE remain unchanged.

## Phase3.2: latest actual development result and final-test boundary

[Actual development500 report](phase32/REPORT.md): one private saved Kaggle job **361672148**, source36702cb, all500 reserved IDs /20 chunks independently PASS, no retry. Wall669s; peak allocated7.328GiB on one T4. Identical answer/label/state caches acrossR0–R3; frozen temperatures; original FP16 branch separate; final scientific row/top-right bitwise invariant. All mathematical/provenance/tensor/chunk checks and independent AUROC/bootstrap replay passed, with no tolerance changes.

Primary lexical accuracy226/500(45.2%). R0/R1/R2/R3 IC AUROC0.662667/0.666737/0.661343/0.667334. Predefined R2−R0 difference **−0.001324**, exploratory95% interval**[−0.015713,+0.012968]**, inconclusive relative to zero and±0.01. The development result does not select a method or establish held-out equivalence. R3 preserves every cell margin rank but changes aggregate rankings; R2 changes13.6% of the top-quarter accepted set. Naive averaging, ties/saturation and gamma/RMS effects are descriptive diagnostics.

The [evaluator/generation review](phase32/EVALUATOR_AND_GENERATION_REVIEW.md) confirms lexical false positives/negatives, alias breadth, and verbosity penalties: four cap hits and all48 answers over20 words are primary-negative. No answer/label/prompt/stop/evaluator was changed. The scientific claim stays scoped to the approved reconstructed lexical target; full historical procedures and semantic correctness are not claimed recovered.

[Final-test source/notebook and guide](phase32/TEST_EXECUTION_GUIDE.md) prepare exact n2000,80 chunks25, automatic encrypted outcome checkpoints, offline private key and separate explicit unseal/analysis gates. CPU tests use exposed development caches plus synthetic2000 encrypted checkpoints and block actual test-file access. **No actual test text/reference/outcome was opened, generated or unsealed.** Source/model/labels/prompts/readouts/temperatures/aggregation and the10,000 paired-bootstrap±0.01 held-out analysis are locked. GO to request a newly authorized fixed-protocol test; do not launch or unseal now. D and E remain unchanged.
