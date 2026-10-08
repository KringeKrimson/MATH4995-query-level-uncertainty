# Phase 1.5: dual-mode smoke test preparation

The GPU smoke test is prepared. All preparation and validation used cached inputs/tokenizer/config and a random tiny CPU model. No pretrained model inference was performed, and no authors' source or method was edited. The only external network action needed for this phase is the requested Git push.

## Mode definitions and evidence

**CURRENT_CODE_BEHAVIOR** calls the authors' unchanged `QLUncertainty.estimate(question, last_k_token=3, examples=[])`. It uses `utils.create_prompt`, `apply_chat_template`, `InternalConfidence.calulate_p_yes`, and `InternalConfidence.aggreagate` exactly as the current API does. Phi's reproduction setting is 3; the public API default is 6, but both select the same two available rows here.

**PAPER_REFERENCE_BEHAVIOR** constructs the same messages using `utils.create_prompt`, removes only the final literal ` </Question>` from the final user message, renders the same chat template, then calls the unchanged `InternalConfidence.estimate(rendered_prompt, 3)`. No alternate forward pass, output normalization, unembedding, Yes/No rule, or IC weighting method is implemented. This is a separate diagnostic wrapper; it does not patch the API.

The complete retained token sequences for all ten reconstructed reference-mode prompts match their saved authors' `query_tokens` exactly. This establishes the token-position behavior. It does **not** establish the original historical system prompt, model revision, attention backend, precision, or environment. The repository does not record enough information for that claim. The chosen reconstruction keeps the current system prompt and changes only the closing tag. No numerical agreement with the stored historical matrices is required.

## Complete prompts and token positions

For source example 0, these are the complete rendered strings. Each displayed line break is a literal newline; both strings end with a newline after `<|assistant|>`.

CURRENT_CODE_BEHAVIOR:

```text
<|system|>
You are a helpful assistant that assesses whether you can provide an accurate response to a question. Respond only with 'Yes' or 'No' to indicate whether you are capable of answering the following question.<|end|>
<|user|>
<Question>: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? </Question><|end|>
<|assistant|>
```

PAPER_REFERENCE_BEHAVIOR:

```text
<|system|>
You are a helpful assistant that assesses whether you can provide an accurate response to a question. Respond only with 'Yes' or 'No' to indicate whether you are capable of answering the following question.<|end|>
<|user|>
<Question>: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?<|end|>
<|assistant|>
```

`checks/phase15_mode_audit.json` records the complete literal prompts/messages, all token strings and IDs, the final 12 token positions, retained boundaries, and selected positions for **every** example/mode. Positions below are zero-based absolute indices into the full rendered prompt; relative offsets count backwards from the end.

| Property | CURRENT_CODE_BEHAVIOR | PAPER_REFERENCE_BEHAVIOR |
|---|---|---|
| Final user message | `<Question>: {raw question} </Question>` | `<Question>: {raw question}` |
| System message / examples | Current instruction, no examples | Identical |
| Example 0 total tokens | 94 | 91 |
| Last `Question` match | Closing tag | Opening marker |
| Example 0 retained start | 92 | 48 |
| Example 0 retained count | 2 | 43 (question plus suffix) |
| Final tokens near extraction | `?`, `▁</`, `Question`, `>`, `<\|end\|>`, `<\|assistant\|>` | `?`, `<\|end\|>`, `<\|assistant\|>` |
| Selected token strings | `<\|end\|>`, `<\|assistant\|>` | `?`, `<\|end\|>`, `<\|assistant\|>` |
| Selected IDs | `[32007, 32001]` | `[29973, 32007, 32001]` |
| Example 0 selected positions | `[92, 93]` | `[88, 89, 90]` |
| Suffix-relative positions | `[-2, -1]` | `[-3, -2, -1]` |
| Requested final-k selection | 3; only 2 rows exist | 3 of all retained rows |
| Real-model selected matrix | 33 layers × 2 tokens | 33 layers × 3 tokens |
| Yes / No IDs | `[[3869], [1939]]`, decode to `Yes` / `No` | Identical |
| Layer indices | 0–32 | Identical |
| Attenuation locality | `w=1.0`, default `s=1` | Identical |
| Token weights | `[0.2689414214, 0.7310585786]` | `[0.01321288695, 0.26538792877, 0.72139918427]` (approximately) |
| Layer weights | Same normalized 33-entry vector centered at 32 | Identical |

For all selected examples, the reference-mode third-from-last token is `?`. Absolute positions vary with question length. No truncation is allowed.

The 33 returned states are: index 0 embeddings; indices 1–31 outputs after blocks 1–31; index 32 output after block 32 **and final RMSNorm**. Intermediate states go directly to the authors' `lm_head` without an extra normalization. The head remains bias-free, P(Yes) is normalized over Yes/No only in the model dtype, and aggregation is unchanged. Cache behavior, padding, tokenizer special-token defaults, FP16 loading, eager attention, and pinned model revision are the same across modes.

The final `</Question>` changes both sequence length **and the context available to suffix tokens**. Adding the question-mark position changes the token set and normalized token weights. Therefore, IC/naive-average differences combine these effects; they do not isolate a single causal effect. The top-right difference compares the same final assistant-token role under two different prompt contexts.

## Execution and saved evidence

`run_dual_smoke.py` loads one model outside both loops. It then makes 20 forward passes: two modes for each of the same first ten bundled GSM8K records. The current mode calls the public API; the reference mode calls the same lower-level IC implementation with the reconstructed prompt. A passive `lm_head` hook saves observations and returns `None`, leaving the forward computation untouched. Completed mode runs are checkpointed separately, so an interruption between modes does not require repeating the completed mode.

Artifacts live in `MyDrive/MATH4995/phase1.5/phi3-gsm8k-dual-n10/`:

- `manifest.json`: pinned sources/config, runtime versions, session timings, model allocation count, GPU name.
- `{MODE}/sample_000.json` through `sample_009.json`: raw question and hash, exact prompt/messages, all IDs/tokens, final 12 tokens with absolute/relative positions, selected positions, full retained-token P(Yes) matrix and complete selected-token matrix, layer indices, Yes/No decode, weights, top-right, naive average, IC, reconstruction, timing and memory observations.
- Matching `.pt` files: IDs, selected hidden states across all returned states, Yes/No logits across retained positions, selected P(Yes) matrix. Real hidden shapes: `[33,1,2,3072]` and `[33,1,3,3072]`.
- `sample_000_comparison.json` through `sample_009_comparison.json`: scalar differences, full aligned probability differences, identity evidence, and check verdicts.
- `summary.json`: ten completed pairs, twenty mode runs, verdict and mean IC difference.

All differences use **REFERENCE minus CURRENT**. Heatmaps align on relative offsets `[-3,-2,-1]`. Current has no `-3` entry; it is represented as `null`/N/A, never zero. The difference heatmap displays only the two shared suffix positions, with the unmatched position masked.

The analysis command is entirely offline/CPU and needs only Python's standard library:

```bash
python capstone/analyze_dual.py --run /path/to/phi3-gsm8k-dual-n10 --out /path/to/analysis
```

It validates the JSON evidence and tensor checksums, reconstructs both ICs/differences, and produces:

- `comparison.csv`: all three scores for both modes, differences, counts, question and diagnostics.
- `analysis.html`: a self-contained comparison report with three colored numerical heatmap tables (average current, average reference, shared-token difference) and per-example prompt/token evidence. It uses no CDN, plotting package, or network.
- `average_current.csv`, `average_reference.csv`, `difference_reference_minus_current.csv`: numerical heatmap data with the unmatched column left empty.
- `diagnostics.json`: verdict and suspicious-example flags. Fixed review flags: |ΔIC| > 0.10, shared-state |ΔP| > 0.25, top-right saturation <=0.01 or >=0.99, or identical final scores. These flags do not assert an implementation failure or tune the method.

## Automatic checks and completed CPU verification

Every mode record is checked for finite P(Yes) in [0,1], exact expected selected/retained matrix dimensions, normalized nonnegative attenuation matching `exp(-distance²)`, expected layer count/indexing, correct Yes/No IDs/decoding, suffix strings/IDs/positions, and independently reconstructed IC within `1e-12`. Top-right and naive-average values are also reconstructed. Pair checks require identical raw questions, hashes, source indices, layer indices, target IDs, system messages, and shared suffix IDs. The reconstructed reference retained sequence must match the bundled historical token sequence **before** model loading.

Completed checks used offline flags and the existing cached tokenizer/config. They include:

- All ten reference retained sequences match the stored sequences exactly.
- Twenty tiny random CPU-model mode runs pass; current-mode ICs equal the earlier Phase 1 tiny scores exactly.
- One model allocation handles both modes; a complete rerun skips all completed mode runs.
- A missing reference-mode result is recomputed while the other 19 results are retained.
- Negative controls reject bad probability range, weight normalization, layer count, matrix dimensions, Yes/No decoding, IC reconstruction, selected positions, and mismatched paired questions.
- The offline analysis runs and writes the comparison/heatmap artifacts; notebook code cells compile.
- Authors' source matches the pristine checkpoint byte for byte.

Evidence is in `checks/phase15_validation.json` and `checks/phase15_cpu_analysis/`. The latter is a **random tiny CPU-model fixture**, explicitly labelled `CPU_PIPELINE_PASS_ONLY`; it is not a pretrained-model result.

## First Colab session and manual cells

Allow approximately **15–25 minutes** for a first T4 session, mostly dependency setup, downloading about 7.6 GB of weights, loading, and Drive writes. The 20 short-query forward passes should occupy a smaller portion of the session, approximately a few minutes. These are planning estimates, not measured pretrained T4 timings; bandwidth and Colab allocation vary. The manifest saves actual loading time and every mode's run time. Expected VRAM remains roughly 9–12 GiB for these short prompts; use a 16 GB T4, full FP16, without quantization.

Use the updated existing `colab/MATH4995_phase1_smoke.ipynb`. Select a T4, provide the read-only `GH_TOKEN` secret, then manually run the **seven numbered code cells in order**:

1. Mount Google Drive and clone/pull; approve the Drive prompt.
2. Install dependencies, check CUDA, define output folders.
3. Tokenizer/config-only CPU preflight and both prompt/position plans.
4. Replay ten saved authors matrices on CPU.
5. Run both modes with one pretrained model load. **This is the only pretrained inference cell.**
6. Analyze saved artifacts on CPU.
7. Display the comparison/heatmaps and PASS/FAIL verdict.

Running “Run all” is equivalent, with the Drive permission prompt handled interactively. To resume after disconnect, rerun these cells with the same output directory. Cell 5 skips completed mode runs and reloads the model only if unfinished mode runs remain. Cached model files may need downloading again after a runtime replacement.

## PASS / FAIL

**PASS:** `diagnostics.json` reports `GPU_SMOKE_PASS`, all ten pairs/twenty mode records complete with valid checksums, real model has 33 returned states, selected matrices are 33×2 and 33×3, every identity/token/weight/probability/IC check passes, and cell 7 completes. Different probabilities and IC scores are expected and allowed. Review flags warrant inspection but do not fail the numerical smoke test.

**FAIL / incomplete:** any failed check, unexpected token boundary, missing/mismatched/corrupt artifact, failed model load, GPU OOM, or unfinished pair. Fix or resume, then rerun analysis. `CPU_PIPELINE_PASS_ONLY` is never a GPU PASS. Exact agreement with historical probabilities, higher accuracy, AUROC, or “better” IC in either mode is not part of the smoke-test criterion.

No full dataset, AUROC reproduction, center selection, calibration, or extension is enabled or performed.
