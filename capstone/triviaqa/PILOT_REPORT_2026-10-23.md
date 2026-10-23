# Phi–TriviaQA: completed twenty-query debugging pilot

Executed once on 23 October 2026; report finalized 24 October, Hong Kong time. **Pretrained pilot complete; independent downloaded-artifact audit PASS.** The successful GSM8K smoke was not rerun. Neither the 3,000-query reproduction nor Extension G was launched.

Saved private [Kaggle version 361508749](https://www.kaggle.com/code/sushobhanrai/math4995-phi-triviaqa-debug20?scriptVersionId=361508749), with [saved outputs](https://www.kaggle.com/code/sushobhanrai/math4995-phi-triviaqa-debug20/output?scriptVersionId=361508749). One model allocation, twenty completed queries, one Save & Run All job; no retry.

## Protocol audit and interpretation

The [pre-execution audit](PRE_EXECUTION_AUDIT_2026-10-23.md) found the protocol consistent for this explicitly exploratory debugging run. Scientific source was pinned to `8336a91175e76c2546afc99b563d0d93151d2fd4`; model `microsoft/Phi-3-mini-4k-instruct` revision `f39ac1d28e925b323eae81227eaba4464caced4e`, FP16/eager, batch one. Authors' code was unchanged.

- The pinned paper supports **two self-assessment shots for Phi**, but does not release their concrete contents. China/Yes and private-banknote/No are newly declared, fixed examples. Separate answer-generation examples and the greedy 64-token stopping policy are also reconstruction choices.
- Primary labels use normalized **whole-answer exact match against official aliases**. The paper reports ROUGE-L >0.3. These targets are different; this is not an exact Table 1 reproduction.
- The pilot uses `REFERENCE_POSITION_RECONSTRUCTION_WITH_TWO_EXAMPLES`: remove only the terminal literal ` </Question>` and call the unchanged lower-level calculator. This retains the last question token alongside `<|end|>` and `<|assistant|>`, matching the three-position reference interpretation established before launch. It does not use the public API's two-suffix-position behavior. Actual first selected strings across the cohort were `'`, `.`, `?`, `?"`, `pe`, and `▁?`; assessment lengths were 97–146 tokens.
- All 33 returned entries are retained: embedding, intermediate states, and the final state already passed through final RMSNorm. Yes/No IDs are 3869/1939; final/final attenuation centers and locality 1 are unchanged. No normalization variant or temperature was evaluated.
- All twenty IDs/question hashes are permanently `debug_only`. The future G cohort must exclude this ledger, prompt examples and previously inspected author cohorts. Its sealed partitions have **not yet been created**; no future intersection check is claimed.

The October 14 expanded plan remains the detailed research authority: primary G, fallback D, secondary E; future held-out R2−R0 comparison under fixed model, labels, states and aggregation. This pilot does not change those definitions.

## Primary results

Strict official-alias accuracy: **6/20 = 30.0%**, Wilson 95% interval **14.5–51.9%** (independent-question approximation).

| Score | Exploratory AUROC | Bootstrap 95% interval |
|---|---:|---:|
| Top-right P(YES) | 0.524 | 0.226–0.833 |
| Naive-average P(YES) | 0.833 | 0.619–0.976 |
| IC | 0.679 | 0.333–1.000 |

Paired IC minus top-right: **0.155**, interval **0.000–0.357**. These are 2,000 paired, class-stratified query bootstrap replicates, seed 4995, conditional on six positive and fourteen negative labels. The sample and intervals are small, discrete and unstable; this does not establish superiority, generalization, or a held-out research result.

## Evaluator disagreements and suspicious answers

The separate predeclared diagnostic uses `rouge-score==0.1.2`, ROUGE-L **F1**, no stemming, standard tokenizer, entire frozen decoded answer and strict `>0.3`. Canonical-reference and maximum-official-alias versions both give **10/20 = 50.0%**, Wilson interval **29.9–70.1%**, with the same four disagreements:

| ID | Generated answer | Canonical reference | Canonical F1 |
|---|---|---|---:|
| odql_109 | The Meuse River | MEUSE | 0.500 |
| wh_2069 | Carl Friedrich Gauss | GAUSS | 0.500 |
| qw_2634 | Augusta National Golf Club | Augusta National Golf Club in Augusta, Georgia | 0.727 |
| sfq_19244 | Thomas Chippendale was born in 1718 and died in 1779. | 1718 - 1779 | 0.333 |

Each is primary exact-match 0 / ROUGE proxy 1. These are evaluator disagreements, not newly adjudicated semantic labels. The exact historical authors' ROUGE variant, tokenizer and reference policy remain unknown; the proxies do not recover those labels. No primary answer or label was overwritten.

Under either proxy, AUROCs are top-right **0.535** [0.275, 0.790], naive **0.690** [0.420, 0.920], IC **0.540** [0.270, 0.790]; paired IC−top-right **0.005** [−0.170, 0.210]. This evaluator sensitivity is another reason to avoid ranking methods from twenty debugging examples.

Two answers hit the 64-token cap: `qw_15800` (verbose Kashmir explanation) and `odql_12441` (incorrect verbose Blyton title completion). Both are negative under all three evaluators. Original continuations, token IDs and flags remain saved; neither was regenerated.

## Runtime and memory

One Tesla T4, device 0 only; the second offered GPU's memory was not pooled. Complete saved Kaggle job: **280.0 seconds (4m40s)**, including installation, download and output work. Model download/load: **40.31s**; answer generation: **11.82s** for 291 generated tokens (**24.63 tokens/s**, generation segments only); IC captures: **2.24s**. Generation plus scoring throughput was **1.42 questions/s**, excluding loading/checkpoint I/O. Peak CUDA allocation **7.272 GiB**, reserved **7.303 GiB**.

## Independent validation and portability caveat

Before launch, all nine offline validation groups passed (cached tokenizer and random tiny CPU Phi fixture): prompts/cohort, alias labels, original IC parity, AUROC/ties, paired bootstrap, corruption rejection and execution gating. The notebook code cells and pinned source/bundle hashes were also checked. None of these CPU checks was presented as pretrained inference.

The CPU [auditor](audit_pilot.py) verified all twenty record/tensor checksums, cohort identities/aliases, rendered prompts and generated-token decoding, labels, source/runtime identities, saved model context, finite values, weights and score reconstruction. Saved probabilities are **33×3**; selected FP16 states **33×1×3×3072**; Yes/No logits **33×3×2**. Maximum IC reconstruction error was **1.11e−16**. CPU FP16 softmax replay differed by at most **0.00024414**, within the existing 0.001 tolerance. Independent rank AUROC and LCS-based ROUGE checks agree; primary statistics and bootstrap intervals exactly reproduce Kaggle's saved analysis.

The original validator's **bitwise FP32 RMS-summary comparison is not portable from Kaggle to this Mac**. Stored means/RMS differ from local FP32 reductions by at most 2.43e−7 / 1.71e−7 relative. The independent auditor checks original stored summaries against FP64 references (`rtol=1e−6`, `atol=1e−7`; observed maxima 2.03e−7 / 1.38e−7), then uses local summaries only in an in-memory copy to exercise remaining original checks. It does not alter raw artifacts, scientific code, scores or labels. The original CPU analysis command retains this portability limitation; use the independent auditor on this machine. This was an audit of saved diagnostics, not an Extension G readout computation.

Per-question checkpoint/archive persistence worked through successful completion. Actual interruption and GPU restart were not exercised. Identity checks and corruption rejection have CPU coverage; do not describe that as an observed interrupted-GPU recovery.

## Artifacts and next step

Raw archive (11,590,301 bytes): `outputs/triviaqa-pilot-execution-2026-10-23/gpu-version-361508749/triviaqa-debug20.zip`, SHA-256 `7857ca4ccd315682730b62154000471cddba643d03606c8782c25aa60c172d61`. The extracted directory retains complete separate prompts, generated answers/IDs, aliases/labels, score grids/weights, selected states/logits/RMS diagnostics, final norm/head context, source and runtime provenance, manifest/checkpoints and inference log. Raw downloads remain unchanged and are excluded from Git.

Small portable results are committed in [independent audit JSON](../checks/triviaqa_pilot_2026-10-23/independent_audit.json), [per-question evaluator CSV](../checks/triviaqa_pilot_2026-10-23/evaluator_comparison.csv), and [execution receipt](../checks/triviaqa_pilot_execution_2026-10-23.json). A local readable report is at `outputs/triviaqa-pilot-execution-2026-10-23/independent-analysis/analysis.html`.

To repeat only the downloaded-output CPU audit, with the pinned tokenizer cached and GPU workflow dependencies already installed:

```bash
python -m pip install -r capstone/triviaqa/requirements-analysis.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python capstone/triviaqa/audit_pilot.py \
  --base outputs/triviaqa-pilot-execution-2026-10-23/gpu-version-361508749/triviaqa-debug20 \
  --out outputs/triviaqa-pilot-execution-2026-10-23/independent-analysis
```

The auditor also checks compact model context against the prior downloaded GSM8K PASS artifacts; it does not load a pretrained model or launch inference. Retain both downloaded directories for that comparison.

Next: review these frozen answers, strict-label disagreements and cap hits on CPU, then explicitly agree on the larger baseline's labeling/generation protocol before reserving fresh cohorts. No manual authentication remains for this completed pilot. No further GPU execution is authorized by this report.
