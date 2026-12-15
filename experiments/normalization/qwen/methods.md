# Prospective Qwen replication — protocol v1.0

26 October 2026, Hong Kong. **Preparation and reservation authorized; pretrained development/test execution and test unsealing are not authorized.** This final preparation specification implements Phase4A v0.1 without outcome-based changes. The machine-readable authority is [protocol_v1.json](protocol_v1.json); the immutable scientific/statistical identity is [analysis_lock_v1.json](analysis_lock_v1.json).

## Question, target and fixed comparison

Does the practically small Phi weighted-IC AUROC sensitivity to intermediate full final RMSNorm also occur in Qwen, alongside intermediate/selection sensitivity? **R0 raw versus R2 full final RMSNorm is the only primary contrast.** One generated answer, correctness label and assessment-state cache serve both. No backbone/answer-generation normalization is changed. No model, prompt, alpha, center, margin, sample size or evaluator is chosen using Qwen outcomes or Phi's post-hoc findings.

Primary correctness remains **whole-answer canonical-reference ROUGE-L F1 strictly >0.3**, `rouge-score0.1.2`, no stemmer, unrounded, canonical official value unchanged. Supplements: strict official-alias EM, maximum-alias ROUGE-L>0.3, continuous maximum-alias token F1. These are reconstructed lexical targets. Neither historical scoring recovery nor semantic truth is claimed; manual judgments cannot overwrite labels.

## Model, license and changes from Phi

**`Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1`**, identical tokenizer revision. All nine public metadata/tokenizer files are rehashed against the Phase4A audit. Native Transformers4.49.0 `Qwen2ForCausalLM`, no remote code. BF16-distributed checkpoint will be explicitly cast to FP16 on one visible T4; batch1, eval/no-grad, eager attention, seed4995, TF32 disabled. No quantization, offload, training, sampling, compilation or multi-GPU pooling. Actual pretrained state/head/norm/finiteness checks remain future gates.

The pinned [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE) expressly permits non-commercial research/evaluation and is not Apache2.0. This academic research use fits that stated scope, subject to its terms. Model-material redistribution requires the agreement/attribution/modification notices; weights are not redistributed in Git or the private source input. The repository is ungated: no Hugging Face login/license-click UI is needed for the proposed download, but use constitutes acceptance of the license. No commercial-use authorization is inferred.

| Control | Phi completed study | Qwen v1.0 |
|---|---|---|
| Returned state grid | 33 entries ×3 tokens, width3072 | **37 entries ×6 tokens, width2048** |
| Indexing | Embeddings0, intermediate1–31, normalized final32 | Embeddings0, intermediate1–35, normalized final36 |
| Final norm | Pretrained RMSNorm gamma, ε10⁻⁵ | Pretrained `model.norm.weight` gamma, **ε10⁻⁶** |
| Output head | Bias-free projection | Bias-free `lm_head`, **tied to input embeddings** |
| Standalone Yes / No | 3869 /1939 | **9454 /2753**, exact decode checked |
| Serialization | Phi native template | **Qwen native ChatML**, no extra BOS |
| Readout positions | Final3 reference reconstruction | **`QWEN_REFERENCE_SUFFIX6`**, final6 |
| EOS /pad | [32000,32001,32007] /32000 | **[151645,151643] /151643** |
| Scientific precision | Shared FP16 cache→one-thread CPU float32; float64 aggregation | Same common-backend policy; no assumption of cross-model representation equivalence |

`Qwen2Model.forward` appends pre-block hidden states and then the final norm output: the unnormalized last-block output is not an extra returned entry. **Never normalize entry36 again.** The adapter captures pre/post-final-norm selected tensors with a native hook; final returned-state/hook identity is exact. State count and tied active head/gamma identity are checked again on the future pretrained model.

R0 computes two-row linear logits from each cached state, subtracts Yes−No, then float32 sigmoid. R2 normalizes **entries0–35 only** by `h*rsqrt(mean(h²)+10⁻⁶)*gamma`, then uses the identical two-row head and arithmetic. Entry36 logits/margins/probabilities are copied from R0 bit-for-bit. This common float32 counterfactual readout is distinct from native FP16 norm rounding: native RMSNorm computes its variance in float32, casts normalized h to input dtype and multiplies gamma. A separate **native FP16 R0 two-row projection/softmax diagnostic** is saved and never substituted for scientific R0/R2. No R1/R3 fitting or learned lens is added.

## Prompts, positions and causal context

Answer/assessment **message contents and examples are byte-identical** to `capstone/phase3/protocol_v1.json`: France→Paris and Hamlet→William Shakespeare for answers; China→Yes and inaccessible banknote serial→No for capability assessment. Preserve the original short-answer system instruction/whitespace. Final assessment user content is `<Question>: {question}`, without the terminal ` </Question>` tag. The examples are reconstructions; the original concrete examples and complete historical environment remain unavailable.

Render the pinned Qwen chat template with `add_generation_prompt=True`; tokenize once with `add_special_tokens=False`, no truncation or raw-question stripping. Full prompt strings, messages, all input IDs, selected absolute indices/IDs/token strings and character offsets are saved per query. The exact five-token suffix is `[151645,198,151644,77091,198]`: end-of-message, newline, start-of-message, `assistant`, newline. The six-window adds the terminal question token. This is a predeclared model-specific adaptation supported by the released Qwen14B evaluator's six-position setting, not recovery of a historical Qwen3B protocol.

Weights are frozen separately as `a_l∝exp[−(l−36)²]`, `b_t∝exp[−(t−5)²]`, α=1; normalize each vector in float64. **No tuning.** Exact vectors are in [positional_weights.json](evidence/positional_weights.json).

| Relative position | Meaning | Token weight |
|---|---|---:|
| −6 | Last question token | 1.00178586948106×10⁻¹¹ |
| −5 | `<\|im_end\|>` | 8.11755497786411×10⁻⁸ |
| −4 | Newline | 0.0000890197995409178 |
| −3 | `<\|im_start\|>` | 0.0132117096725457 |
| −2 | `assistant` | 0.2653642824463524 |
| −1 | Newline | 0.7213349068959933 |

The last three **structural** tokens receive **99.9910899%** of token mass; the direct last-question-token mass is about10⁻¹¹. Final returned entry36 receives **72.1334907%** of layer mass, entry35 receives26.5364282%, and entry34 receives1.3211710%. The final-entry/final-newline cell alone receives **52.0324048%** joint mass. Thus this protocol primarily reads question-conditioned template states; it does not primarily average lexical question tokens.

Every selected suffix position follows the entire question in the sequence. In full causal attention it can attend to every question token. All87,378 eligible exact-text representatives, including all2,100 reserved questions, passed suffix/offset checks before selection. A tiny random CPU Qwen additionally verifies zero attention to future tokens, positive attention from each suffix state to the question and a changed suffix state when a question token changes. Native configured window32768 exceeds the experiment's≤4096 context budget, so it cannot remove any question from this causal context. This demonstrates availability, not a guarantee that a trained model uses the information well. The whole question need not receive direct aggregation weight to affect these hidden states.

## Generation and context

Create a fresh `GenerationConfig`, whose complete dictionary is frozen in [generation_effective_v1.json](generation_effective_v1.json). **Greedy128**, one beam, cache enabled; EOS[151645,151643], pad/bos151643; repetition/length penalties1, no-repeat-ngram0, no forced/bad tokens. Sampling knobs are explicitly `None`, preventing inherited Qwen sampling or repetition_penalty1.05. Decode all continuation tokens, skip specials, disable cleanup as in the pinned tokenizer, strip outer whitespace only. No adaptive retries, answer extraction, corrections, cap exclusions or source replacements. A length128 answer ending in EOS is EOS-terminated. Empty decoded EOS-only answers remain eligible outcomes.

Require answer input length+128≤4096 and assessment input length≤4096. Raw questions are preserved byte-for-byte; reserved native ChatML strings, context overflow or suffix/offset failures are excluded **before reservation**, with counts reported. No result-dependent truncation or eligibility change.

## Cohort and statistics

Official TriviaQA train source at the pinned Phase4A revision/configuration. The source/exposure hash audit and deterministic exact/near-duplicate graph rebuild pass. New reservation: **100 development +2,000 sealed test**, seed `MATH4995-QWEN-R0R2-v1-2026-10-26`, SHA256(seed+colon+canonical-question SHA256), source-ID ties. All previous debugging, inspected authors' records, prompt examples, public CPU fixtures and all3,000 Phi research questions/components are excluded. No answerability/outcome stratification. [Reservation report](RESERVATION.md), [metadata manifest](cohort_manifest_v1.json).

Primary: **AUROC(R2 weighted IC)−AUROC(R0 weighted IC)**. Correctness-positive orientation; ties get half credit. **10,000 paired correctness-class-stratified query percentile bootstrap**, PCG64 seed4995, fixed observed class counts, linear2.5/97.5 quantiles, practical margin **±0.01**. Strict interval containment supports practically small sensitivity; beyond a practical boundary supports a directional effect; boundary crossing is unresolved. Containing zero alone is insufficient. One class→undefined; <100 of either class→precision warning, no replacement or expansion.

Descriptive diagnostics: shared-final/intermediate decomposition, intermediate-only and naive AUROC, Spearman/pair reversals, margin/probability ties/endpoints, score shifts, evaluator disagreements and lengths/caps. Selection at25%: k25 development/k500 test, SHA256(Qwen seed+colon+source ID) label-free ties, overlap/churn and accepted lexical errors. No calibrated deployment threshold or risk certificate. Development metrics are exploratory and cannot gate proceeding based on favorable accuracy/AUROC. Only the untouched Qwen test can support its new prospective primary claim. The old Phi primary and post-hoc analyses retain their classifications.

Compare within-model patterns across models, with accuracy/evaluator distributions alongside AUROC. Architecture, tokenizer, gamma/epsilon, prompts' serialization, grid width, answers and label distributions jointly differ. Do not pool cohorts into an isolated architecture effect or directly compare their hidden-state coordinates.

## Numerical, resource and operational gates

Finite FP16 states/head/gamma; active tied-head identity;37×1×6×2048 shape; exact final-row invariance. Common float32→independent float64 margins: atol2×10⁻⁴+rtol2×10⁻⁵×absolute reference. Saved float32 margin→float64 sigmoid: absolute2×10⁻⁷. IC/components/weight sums:10⁻¹². Native FP16 probability replay from its own saved logits:0.001. RMS diagnostics use atol10⁻⁷/rtol10⁻⁶, inherited from the Phi cache checks. These tolerances are fixed, not loosened to obtain passing checks; native FP16 and common float32 need not be identical.

One visible T4, peak reserved memory **<13 GiB**. Record loading and per-query allocated/reserved peaks separately. At query10 and thereafter, development extrapolation is fixed as `total recorded loading seconds +1.2×2000×mean complete-query compute seconds`; require≤4hours. The20% allowance is an operational planning convention, not a confidence bound. A hard13GiB/session4hour gate stops after preserving the current complete record. Actual GPU measurements and current quota remain unknown until a separately authorized run.

First ten durable development records receive an independent float64/evaluator replay before query11. Continue the same model allocation to100, with atomic query folders and immutable chunks25. A complete checkpoint runs CPU audit without allocating another model; partial recovery validates every committed record and cannot regenerate it. Uncommitted staging, corruption or runtime/model mismatch causes a stop for review.

Development100 must pass full capture/resource/native scientific checks and independent CPU review before separately authorizing test2000. Future test results use a dedicated public-key hybrid AES-GCM/RSA envelope **before any durable record write**; chunk manifests contain hashes/bindings only. The private key stays local, outside Git/Kaggle. The held-out analysis lock is already frozen. Public archive/membership/source checks precede any separately authorized local unseal; ciphertext integrity alone is not independent scientific validation. No automatic test launch/unseal exists in the development notebook.
