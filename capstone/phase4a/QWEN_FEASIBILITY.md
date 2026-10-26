# Qwen independent-validation feasibility, v1.0

26 October 2026. **CPU feasibility passes; pretrained FP16 execution remains untested.** Recommendation: retain the initially nominated Qwen2.5-3B-Instruct. Selection is based on architectural contrast, size and licensing suitability, with no Qwen model outcomes inspected. This is a second architecture implementation, not a second normalization layer type: both models use RMSNorm.

## Verified metadata and implementation

Pinned model **`Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1`**, resolved from the public official model API on October 26. Tokenizer uses the identical revision. Only nine public metadata/tokenizer files were downloaded; no pretrained weight shard was downloaded or loaded. Complete SHA256 identities, native chat template, config, original generation config and source hashes are in [CPU audit](evidence/qwen_cpu_audit.json). The metadata includes a weight **index**, not tensor values.

| Property | Verified behavior |
|---|---|
| Native implementation | Transformers 4.49.0 `Qwen2ForCausalLM` / `Qwen2Model`; no remote code |
| Model size | Shape count 3,085,938,688 parameters; weight-index total 6,171,877,376 bytes, equivalent to **5.7480 GiB** in FP16 |
| Architecture | 36 blocks, width 2048, vocabulary 151936, GQA 16 query / 2 KV heads; tied embeddings/head; Q/K/V attention biases |
| Returned states | **37**: 0 embeddings; 1–35 residuals after blocks 0–34; 36 final block output **after** final RMSNorm |
| Final norm | `model.norm.weight`, a learned 2048-channel gamma; ε=**10⁻⁶**, not Phi's 10⁻⁵ |
| Native norm arithmetic | Upcast h to float32 for mean-square and reciprocal square root, cast normalized state back to input dtype, then multiply by gamma |
| Head | Bias-free `lm_head`; tied to input embedding weight, unlike assuming a separate untied matrix |
| Yes / No | Exact case-sensitive standalone tokens **9454 / 2753**, decoding to `Yes` / `No`; leading-space/lowercase alternatives differ |
| Chat | Pinned ChatML template, explicit system/examples, generation header; no extra BOS under the audited tokenizer defaults |
| Context | Native maximum 32768; proposed experiment limits context to 4096 without truncation, for controlled resources |

The state indexing and gamma/head behavior were additionally checked on a **tiny seeded random CPU Qwen2**, including a non-unit gamma, pre-norm hook, embedding equality, final-state equality and output-projection equality. This validates the implementation contract; it does not validate any pretrained model predictions or actual pretrained gamma values. Actual FP16 casting, finiteness, memory, runtime and model weights/head identity must pass a future development-stage gate.

Official [pinned configuration](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/config.json) and [model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) support the architecture metadata. The local native implementation is pinned by hash in the audit, including where states are appended before blocks and after final normalization.

## Prompt and suffix adaptation

Preserve the exact approved Phi **message contents and examples**, including the reconstructed assessment examples and omission of the terminal ` </Question>` tag. Serialize them using Qwen's pinned native chat template. Complete synthetic/public-fixture prompts, IDs and selected positions appear in [prompt fixtures](evidence/qwen_prompt_fixtures.json), including both answer and assessment prompts. No prospective candidate question is exposed by these fixtures.

In all four audited fixtures the terminal five IDs are:

`[151645,198,151644,77091,198]` → `<|im_end|>`, newline, `<|im_start|>`, `assistant`, newline.

For “What is the capital of France?” the final six are `[30,151645,198,151644,77091,198]`: `?` plus that suffix. Thus selecting Phi's last three would select only `<|im_start|>assistant\n`. These structural positions still attend to the question; structural-only does not mean question-independent, but it differs from the Phi retained-token convention.

Recommend **`QWEN_REFERENCE_SUFFIX6`**: final six positions, all 37 returned entries. The released evaluator explicitly retains six positions for **Qwen2.5-14B-Instruct** (`eval_ql_uncertainty/run_ic.py`); the 3B setting is a transparently proposed adaptation, not a recovered historical 3B protocol. Before reservation/inference, require token/offset verification for every eligible question: exactly the five-token suffix, plus at least one selected token overlapping the question; do not strip raw questions or silently change k to repair failures. Quarantine context/serialization failures during label-blind eligibility and report counts. Within Qwen, R0/R2 use exactly identical selected positions.

## License and permitted scope

The pinned **[Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE)** expressly permits non-commercial research/evaluation; it is **not Apache 2.0**. This proposed academic study fits that stated research scope. Commercial use requires a separate license. Redistribution of model materials/derivatives has agreement, attribution and modification-notice conditions; do not bundle pretrained weights into the capstone source repository. The license says use constitutes acceptance; ungated download does not remove its terms. Confirm institutional suitability and acceptance before future pretrained use. This assessment reads the pinned terms, not a search-result license label.

## Resource estimate and alternatives

One Kaggle T4 with FP16, batch one, eager attention, `CUDA_VISIBLE_DEVICES=0`; do not pool two GPUs. Estimate **8–11 GiB allocated** at this proposed ≤4096 context, with a hard future preflight gate below 13 GiB reserved; actual measurement remains required. Weights alone are 5.748 GiB. A full 4096×151936 FP16 vocabulary projection would add about 1.16 GiB, so avoid projecting every intermediate state over the full vocabulary: retain selected states and use the same common-float32 two-row CPU readout design as Phi. Native answer generation still uses the model's normal output head. No quantization or CPU-offload fallback is silently substituted.

Selected FP16 states cost **909,312 bytes/query** (37×1×6×2048), about 1.78 GiB for 2,100 queries before compression, plus records, logits and provenance. Budget 10–15 GB disk for the model cache, captures and temporary archives. A future 100-development + 2,000-test study is provisionally **45–120 minutes of active single-T4 work**, with 2–4 hours reserved for download/setup/transfer and headroom. These are engineering allowances, not measured Qwen performance or a quota guarantee; extrapolate synchronized development timings before test launch.

| Alternative | Reason considered | Decision before outcomes |
|---|---|---|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Apache 2.0, 1.54B; smaller memory/time demand | Use only if research-license acceptance or resources genuinely block 3B, through a new prospective revision; smaller scale is another changed factor |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Apache 2.0; larger model | Reject for this initial single-T4 FP16 study: roughly 14.2 GiB for 7.61B weights alone leaves insufficient safe working memory; quantization would change the numerical question |

There is no clear reason to replace 3B now. Between Phi and Qwen, architecture, width/depth, tokenizer, gamma/epsilon, chat serialization and generated-answer/label distribution all change. Only the **within-model R0/R2 intervention** isolates the readout transformation under shared states. Compare qualitative/quantitative patterns, not a cross-model causal normalization effect or an absolute AUROC winner.
