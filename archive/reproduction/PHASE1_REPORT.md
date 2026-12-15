# MATH4995 Phase 1 implementation audit

Prepared 8 October 2026. Authors' code is unchanged. No extension, refactor, answer generation, or full-dataset evaluation has been performed.

## Repository and environment

- Local checkout: `/Users/sushobhanrai/Documents/ChatGPT/MATH4995/query_level_uncertainty`.
- Private capstone repository: https://github.com/KringeKrimson/MATH4995-query-level-uncertainty .
- `origin`: private capstone repository; `upstream`: https://github.com/tigerchen52/query_level_uncertainty.git . Authors' default branch is `master`.
- Working branch: `codex/phase1-environment`.
- Inspected upstream commit: `5c15b32a6f9f36688098d0a749cb68bad11e9f23`.
- Pristine checkpoint before any file edits: `fd97b88` (empty checkpoint commit on top of upstream). The authors' Git history remains intact.
- Isolated local `.venv`: Python 3.11.3, torch 2.6.0, transformers 4.49.0, accelerate 1.4.0, numpy 1.26.4, sentencepiece 0.2.0, protobuf 5.29.3. Complete installed versions: `checks/local_environment_lock.txt`.
- Colab uses its supplied CUDA PyTorch and `requirements-smoke.txt`. Its exact runtime versions are captured in the output manifest; it is not assumed identical to local macOS PyTorch.
- Imports use the cloned source directly. No PyPI replacement or edits to upstream packaging.

## A. Exact execution path: one query to Internal Confidence

Trace query: `what is the capital of France`. Exact prompt, input IDs, and tokens are saved in `checks/tokenizer_trace.json` using the pinned real Phi-3 tokenizer.

1. **Entry:** `ql_uncertainty/inference.py:39`, `QLUncertainty.estimate(query, last_k_token=3, examples=[])`. Its IC branch constructs a fresh `InternalConfidence` for each query (`:54`), with default locality `w=1.0` and unspecified centers.
2. **Self-assessment prompt:** `ql_uncertainty/utils.py:19`, `create_prompt`. The system text is:

   ```text
   You are a helpful assistant that assesses whether you can provide an accurate response to a question. Respond only with 'Yes' or 'No' to indicate whether you are capable of answering the following question.
   ```

   The actual user message is `<Question>: what is the capital of France </Question>` (`utils.py:59`). No few-shot examples are used in the smoke test.
3. **Chat formatting:** `inference.py:61`, `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)`. Pinned Phi-3 formats system/user messages with `<|system|>`, `<|user|>`, `<|end|>`, and adds `<|assistant|>`.
4. **Tokenization:** `InternalConfidence.estimate` (`internal_confidence.py:109`) calls the literally misspelled `calulate_p_yes` (`:47`). It tokenizes the rendered string with `padding=True`, `return_tensors="pt"`, `truncation=True`, and moves inputs to `model.device`. It does not explicitly override `add_special_tokens`; retain this behavior. The trace has 59 input tokens. Each selected smoke-test query is checked for absence of truncation.
5. **One transformer forward pass:** `internal_confidence.py:55` calls **`model.model.forward`**, with IDs/mask, `output_hidden_states=True`, `output_attentions=False`, under `torch.no_grad()`. It does not call `generate`, nor the outer causal-LM forward. `use_cache` is left at the model default (`True`); a KV cache is created during the call and discarded afterwards.
6. **Actual hidden-state semantics:** Transformers 4.49.0's `Phi3Model.forward` returns 33 entries for the 32-block model, each `[1, S, 3072]`: entry 0 is the embedding state; entries 1–31 are intermediate block outputs; entry 32 is the last block output **after the final RMSNorm**. The unnormalized last-block output is not separately returned. Every returned entry is used, including embeddings. `checks/phi3_forward_source.txt` records the inspected installed function.
7. **Token boundary:** `internal_confidence.py:62` calls `utils.last_index(tokens, 'Question')`, a backwards substring search, then slices from `start_index + 2`. In this trace it finds `Question` in the **closing tag** at index 55; start = 57. Retained tokens are exactly `['<|end|>', '<|assistant|>']`. The complete question still participates in the causal transformer pass.
8. **Unembedding:** `internal_confidence.py:74–77` loops over every returned hidden state, takes `hidden_layer[:, 57:, :]`, and directly applies **`model.lm_head`** to each slice. Phi-3 has a bias-free linear head with weight `[32064, 3072]`. No extra RMSNorm is applied to intermediate entries. For each entry, the logits are `[2, 32064]` after removing the singleton batch dimension. They represent the next-token distribution at each retained position.
9. **Yes/No logits:** `:78` selects nested target indices `[[3869], [1939]]`, then squeezes to `[2, 2]`. These are the pinned tokenizer's single-token encodings of **`Yes`** and **`No`** (capitalized), in that order. The README's Llama IDs must not be reused for Phi-3.
10. **P(Yes):** `:79–80`, two-class softmax over only the selected logits:

    ```text
    P(Yes | token n, state l) = exp(z_yes) / (exp(z_yes) + exp(z_no))
    ```

    This is conditional normalization over Yes/No, not the full-vocabulary probability of Yes. Original dtype is preserved during this softmax. The authors convert to lists and transpose to `query_probs[token, hidden_state]`, shape `[2, 33]`. `query_results['confidence']` is the last-token/last-state baseline, not aggregated IC (`:88`).
11. **Token selection:** `:112` uses `query_probs[-last_k_token:]`. Configured `k=3` retains only **2** tokens because the current API slice contains 2. This is preserved, not padded or corrected.
12. **Attenuated weighting:** `aggreagate` (`:93`) calls `compute_positional_attention` (`:7`) independently for layers and tokens. Centers default to last indices (32 and 1). Each normalized vector is `exp(-w * (center-index)^2) / sum(exp(...))`. Default asymmetry parameter `s=1` gives symmetric attenuation. The helper's own default `w=0.2` is overridden with IC's **1.0**.
13. **Final score:** `:102–104` multiplies each probability by its layer weight and token weight and sums:

    ```text
    IC = sum_n sum_l token_weight[n] * layer_weight[l] * P_yes[n,l]
    ```

    For this API slice, token weights are `[0.2689414214, 0.7310585786]`. The last three layer weights are approximately `[0.0132117097, 0.2653642824, 0.7213349069]`; earlier entries carry the remaining small mass. `QLUncertainty.estimate` returns this scalar. Higher means more confident; no threshold or calibration is applied.

The runner observes the existing head calls with a passive hook returning `None`. It does not replace the head, prompt builder, transformer, or aggregator. It independently reconstructs IC from the captured P(Yes) matrix and asserts agreement within `1e-12`.

## Actual repository behavior and reproduction limits

| File | Actual role |
|---|---|
| `run.py` | API demo, Llama-3.1-8B-Instruct, hard-coded authors' cache path; no dataset loader |
| `ql_uncertainty/inference.py` | Public method routing and IC prompt/chat construction |
| `ql_uncertainty/internal_confidence.py` | Forward pass, hidden-state head projections, two-class probabilities, attenuation, IC |
| `ql_uncertainty/utils.py` | Self-assessment prompt and backwards substring token search |
| `ql_uncertainty/prompt.py` | Separate answer-generation QA/math prompt helpers; not called by IC |
| `ql_uncertainty/baselines.py` | Other public confidence methods; not called on the IC branch |
| `eval_ql_uncertainty/run_ic.py` | Loads existing labels/probabilities, computes metrics; **does not load a model or produce probabilities** |
| `eval_ql_uncertainty/run_baseline.py` | Loads remote labels and local saved baseline scores, computes metrics |
| `eval_ql_uncertainty/run_rag.py` | Simulates decisions using saved labels; actual code overrides IC with `random.random()` |
| `pyproject.toml` | Hatch build configuration; dependency metadata is placed under `tool.setuptools`, not `project` |

`run_ic.py:157` lists exactly three models: `microsoft/Phi-3-mini-4k-instruct` (last 3 tokens), `meta-llama/Llama-3.1-8B-Instruct` (last 6), and `Qwen/Qwen2.5-14B-Instruct` (last 6). CLI defaults are `--w 1.0 --dev_sample 1000`. Public API default `last_k_token` is 6; our Phi configuration explicitly uses 3.

For each of `trivia_qa`, `sciq`, and `gsm8k`, `run_ic.py:67,79` uses `datasets.load_dataset('Lihuchen/query-level-uncertainty', data_files=..., split='train')`. Model filenames use the lowercased last component of the model ID. It loads:

- `label/updated_{dataset}_{model}.json`: query, reference answer, existing generated text, label.
- `data/{dataset}_layer_p_yes_{model}.json`: query, token strings, full saved P(Yes) matrix, baseline confidence.

It reserves the **last 1000** records as development data and evaluates the preceding records. Its PRR uses random scores and varies; small-sample use of that script is inappropriate. Its additional dependencies are `datasets`, `scikit-learn`, and `torchmetrics`; RAG simulation also requires `matplotlib`. The smoke test does not need these because exactly 20 pinned JSONL records are bundled. Core actual imports require `torch`, `transformers`, and `numpy`; `device_map`/low-memory loading requires `accelerate`. Explicit pins bypass the incomplete package metadata without editing it.

**Important discrepancy:** the first saved Phi/GSM8K matrix has 43 token rows (question text plus `<|end|>`, `<|assistant|>`) and 33 state columns. Evaluation takes its last 3 rows. Current API has only the 2 suffix rows because of the closing tag. The code for producing the published saved matrices and correctness labels is not present in this checkout, and neither original prompt nor original model revision/environment is fully recorded there. Consequently, new API outputs should not be asserted equal to saved reference matrices or Table 1. The pinned current model is a reproducible starting point, not proof of the authors' historical model snapshot.

Other preserved implementation constraints: single-query batches only; nested list target IDs are needed for its indexing; a tensor `target_tokens` leaves its local variable undefined; explicit center index zero is treated as missing by `if not ...`; center indices persist if an `InternalConfidence` instance is reused across sequence lengths. The public API creates a fresh instance, so the smoke test avoids that reuse issue. These have been documented without fixing the authors' code.

## B. Smallest faithful experiment and commands

Use **10 GSM8K queries** from the authors' data (maximum 20), **Phi-3-mini-4k-instruct**, full **FP16**, single-query batches, no quantization, no few-shot examples, `k=3`, `w=1.0`, and eager attention. Two complementary checks:

1. **Saved-reference replay:** exact existing probability matrices through the unchanged aggregator, last 3 tokens. No GPU. The first reference sample gives last-position P(Yes) `0.46875` and IC `0.5833278998819318` at `w=1.0`. These are replayed values, not new inference results.
2. **New model smoke test:** unchanged current API, with every intermediate stage captured. This tests implementation correctness and should be approved before any scale-up. It does not claim paper-table reproduction.

Pinned resources are in `config.json`: model revision `f39ac1d28e925b323eae81227eaba4464caced4e`, authors' dataset revision `450e7712dd880b165a0de4e20d8bb5476d28e4d2`, and `label/updated_gsm8k_phi-3-mini-4k-instruct.json`. Bundled first-20 source records and first-20 reference matrices retain source row indices and have been checked for query alignment. No full dataset needs downloading in Colab.

Open/upload `colab/MATH4995_phase1_smoke.ipynb` in Colab and run its cells. It mounts Drive, clones/pulls the private branch using a Colab secret, installs requirements, runs reference replay, loads the model, and runs 10 queries. To use 20, change `N = 10` to `N = 20`; use the resulting separate output directory.

Equivalent command after cloning/installing on a CUDA host:

```bash
python -m pip install -r capstone/requirements-smoke.txt
python capstone/smoke.py --n 10 --out /content/drive/MyDrive/MATH4995/phase1/phi3-gsm8k-api-n10
```

The host must already supply compatible CUDA PyTorch (>=2.3). Colab does. Local CPU reference command:

```bash
.venv/bin/python capstone/replay_reference.py --n 10
```

## C. Output and persistence

Drive output directory: `MyDrive/MATH4995/phase1/phi3-gsm8k-api-n10/`.

- `manifest.json`: pinned config, source/data/runner hashes, library versions, checkout commit, Python version.
- `sample_000.json` through `sample_009.json`: raw query, exact prompt and tokens/IDs, boundary, Yes/No IDs, P(Yes) matrix, token/layer weights, baseline P(Yes), naive mean, final IC, independent reconstruction, timing, GPU name and measured peak CUDA memory.
- Matching `.pt` files: input IDs/mask, captured hidden states for the selected suffix across all returned states (real Phi expected `[33,1,2,3072]`), Yes/No logits (`[33,2,2]`), and P(Yes) matrix (`[2,33]`). Hidden states/logits retain model dtype. Full vocabulary logits and the entire prompt's hidden tensors are not persisted.
- `summary.json`: completed count and IC scores. `reference_replay_n10.json` is separately saved in the parent Drive folder.

Each tensor file is written before its JSON completion record, using temporary files and rename. The JSON contains a tensor checksum. On restart, completed records with matching checksums are skipped; incomplete samples are recomputed. Run configuration/version/source changes require a new output directory. Drive filesystem writes protect completed samples across runtime loss; a sample interrupted during its write may need rerunning. Model cache is disposable under the Colab checkout; it may need redownloading after runtime replacement.

Existing authors' correctness labels are retained only as provenance. No new answer correctness labels, AUROC, PRR, ECE, thresholds, or full-dataset claims are produced by the smoke test.

## D. GPU estimate and completed verification

The pinned model configuration has 32 blocks, hidden size 3072, vocabulary 32064, and 4096-token context. Instantiating its architecture on the meta device counted **3,821,079,552 parameters**, or **7.117 GiB** of FP16 weights. The selected 20 current-API prompts range from 80–172 tokens. Estimated total VRAM is **9–12 GiB** allowing for activations, KV cache, hidden-state retention, allocator/workspace overhead, and instrumentation. Choose a **T4 16 GB**. A 12 GB GPU may fit, but is not the recommended target; an 8 GB GPU leaves inadequate practical headroom. No FlashAttention installation is needed with eager attention. Estimate details: `checks/memory_estimate.json`.

Completed local validation:

- Real pinned tokenizer/config downloaded and checked, including exact Yes/No IDs and closing-tag boundary.
- 10 authors' saved matrices: exact independent aggregation and query alignment passed; results in `checks/reference_replay_n10.json`.
- 10 examples through the same `Phi3ForCausalLM` class using a **random tiny CPU model**: head capture, probability orientation, scores, tensor persistence, and exact independent IC reconstruction passed. These scores are not pretrained-model results.
- Partial checkpoint resume and complete rerun checked; notebook code cells compile; local dependency check passed.
- Authors' tracked source files compared against the pristine checkpoint; no edits.

Not yet verified: pretrained FP16 model inference on a CUDA GPU, actual peak VRAM, and Google Drive/Colab UI execution. Those are the next smoke-test actions. No full dataset was evaluated.

## E. Manual actions

GitHub CLI is already authenticated and the private repository is created; no local login is needed. The Phi model is public, ungated, MIT licensed and needs no Hugging Face authentication or model-license acceptance.

1. Upload/open the supplied notebook in https://colab.research.google.com/ and select **Runtime → Change runtime type → T4 GPU**.
2. Create a fine-grained GitHub token restricted to `KringeKrimson/MATH4995-query-level-uncertainty` with **Repository permissions → Contents → Read-only**. Add it to **Colab Secrets** as `GH_TOKEN` and enable notebook access. The notebook never saves it in source, URLs, or persistent Git config.
3. Run the notebook cells and approve the Google Drive mount prompt. Only completed artifacts are needed for review; the notebook stops after 10 queries by default.

After reviewing the smoke-test outputs, approve any full-dataset run separately.

## Primary references

- Authors' repository: https://github.com/tigerchen52/query_level_uncertainty .
- Paper: https://arxiv.org/abs/2506.09669 ; implementation comparisons refer to the original reported Phi/Llama/Qwen setup rather than assuming later paper revisions match code.
- Model card/license/eager attention: https://huggingface.co/microsoft/Phi-3-mini-4k-instruct .
- Dataset: https://huggingface.co/datasets/Lihuchen/query-level-uncertainty .
- Inspected transformer implementation: https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/phi3/modeling_phi3.py .
