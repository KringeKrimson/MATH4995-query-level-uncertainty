# Research direction and implementation boundary

Research authority checked 22 October 2026; execution status updated 24 October 2026, Hong Kong time. The latest Phase 3 instruction authorizes label-blind research reservation, CPU R0–R3 implementation/validation and reference-only notebook preparation. It explicitly stops before GPU execution, development/test inference or test unsealing. The Phase 2.2 single debug32 job is already complete. The twenty-query pilot completed on 23 October and remains unchanged. The October 14 G/D/E definitions remain authoritative; no full reproduction or G is authorized.

## Latest authoritative material found

| Source | Date / provenance | Status |
|---|---|---|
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
