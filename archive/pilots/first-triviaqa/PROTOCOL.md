# Protocol: 20-question Phi–TriviaQA baseline debugging pilot

Prepared after the independently verified October 23 GSM8K GPU smoke PASS. **Executed once on 23 October; independently audited PASS.** See the [actual pilot report](PILOT_REPORT_2026-10-23.md). This retained protocol describes the completed baseline implementation check and its recovery procedure, not a request to rerun it. It is not a direct replication of Table 1 or a held-out research experiment. Extension G remains unexecuted.

## Frozen protocol

`protocol.json` fixes the model/revision, FP16/eager attention, 20 unique queries, batch one, a shared model load, greedy generation, prompts, aliases/labels, three selected positions, and final-layer/final-token attenuation centers with locality 1. No search over centers, prompts, bandwidths or temperatures is performed.

The small cohort comes from `mandarjoshi/trivia_qa`, revision `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`, `unfiltered.nocontext`, validation split. The exact Parquet SHA-256, selection seed, data SHA-256, question IDs and question hashes are in `data/cohort_manifest.json`. Selection deduplicates both IDs and normalized question text before deterministic hash ordering; prompt examples are excluded. These twenty questions and their hashes are permanently debugging data. Released authors' labels are included only as provenance, never substituted for new greedy-answer labels.

The [dataset card](https://huggingface.co/datasets/mandarjoshi/trivia_qa) specifies the question/ID/answer-alias structure. The pilot keeps both original aliases and normalized aliases, without evidence documents. Labels use the **entire decoded answer** after TriviaQA's official normalization: lowercase, underscores/punctuation to spaces, remove English articles, collapse whitespace, then exact match against an official alias. No substring matcher, LLM judge or first-line heuristic. This follows the [official exact-match evaluator](https://github.com/mandarjoshi90/triviaqa/blob/master/evaluation/triviaqa_evaluation.py). It is a specified new labeling policy; the authors' historical generation/labeling procedure remains unavailable.

**Pre-execution audit, 23 October:** the pinned conference paper (SHA-256 `d6c22bd0579325467b467a50875485d872746aa27bb51e4657c85e3317d0ae7e`), §4.1 p.7, reports **two self-assessment shots for Phi** and factual-QA correctness using **ROUGE-L > 0.3**. Appendix B p.16 supports the system wording, but neither it nor the pinned release identifies the actual Phi exemplars. Thus the two-shot count is paper-supported; the concrete China/banknote examples, answer-generation examples/stopping policy, strict official-alias labels and reference-position wrapper are declared reconstruction choices. They are not an exact historical protocol. The October 14 plan requires these choices to be frozen, and the pilot satisfies its controls without starting G.

The primary pilot labels remain strict alias exact match. After saving the answers, report a **separate evaluator-disagreement diagnostic** using explicitly defined ROUGE-L F1 (`rouge-score==0.1.2`, no stemming, standard package tokenizer, full decoded answer, strict `>0.3`), once against the canonical official answer and once taking the maximum across official aliases. These are transparent ROUGE proxies, not recovered authors' labels: their exact ROUGE variant/tokenizer/alias handling is unpublished. Never replace the frozen primary labels or compare new answers to historical binary labels as if only the evaluator changed.

Answer generation uses the unchanged authors' `create_qa_prompt`, with two fixed examples (`What is the capital of France?` → `Paris`; `Who wrote Hamlet?` → `William Shakespeare`). It uses `do_sample=False`, one beam, at most 64 new tokens, the pinned model's stop-token IDs `[32000,32001,32007]`, padding ID 32000, and no prompt truncation. Full answer text and generated token IDs are saved. Length-limit hits are flagged and retained under the frozen label rule; they are not silently rerun with a different policy.

Self-assessment is a **frozen reference-position reconstruction**, using the unchanged authors' `create_prompt` system text and lower-level `InternalConfidence`. As in the diagnosed reference mode, only the terminal literal ` </Question>` is removed by the wrapper. The two fixed self-assessment examples are:

1. `What is the capital of China?` → `Yes`.
2. `What is the serial number of the first banknote I ever owned?` → `No`.

These are newly declared baseline examples, not claimed to be the paper's historical examples. The pre-execution audit accepted them for this exploratory debugging pilot. The resulting six-message conversation, complete rendered prompt, token IDs and selected positions are saved. It selects the final **three** positions, ending in `<|end|>`, `<|assistant|>`, using Yes=3869 / No=1939 and all 33 returned states. The third selected token is the actual last question token; it need not be `?` for every TriviaQA question. The answer-generation prompt is separate, and generated answers/labels are never inserted into the self-assessment prompt.

## Execution and recovery

Use the same isolated Python 3.11 / PyTorch 2.6.0+cu124 / Transformers 4.49.0 stack established by the successful Kaggle smoke. Source should be pinned to the commit containing this workflow before upload/launch. No extra package is needed on the GPU: the prepared cohort is bundled. Rebuilding it from Parquet on CPU additionally needs `pyarrow==19.0.1`.

From the repository root, first run the tokenizer-only audit (the model tokenizer/config must already be cached):

```bash
python capstone/triviaqa/workflow.py preflight --out /kaggle/working/triviaqa-preflight
```

The completed pilot used the following GPU command. Retain it for provenance/recovery; do not launch another run without authorization:

```bash
CUDA_VISIBLE_DEVICES=0 python -u capstone/triviaqa/workflow.py run \
  --out /kaggle/working/triviaqa-debug20 --execute-gpu \
  > /kaggle/working/triviaqa-debug20.log 2>&1
```

Run CPU analysis afterward:

```bash
python capstone/triviaqa/workflow.py analyze --out /kaggle/working/triviaqa-debug20
```

This is a separate job/output directory. Do not replace or resume the ten-question GSM8K run with it. The uploadable **`MATH4995_kaggle_triviaqa_pilot.ipynb`** reuses the verified isolated-runtime setup and runs these commands. Its source commit/bundle checksum and code-cell validation are recorded in `../checks/triviaqa_notebook_preparation_2026-10-23.json`. The exact credential-free bundle is retained locally at `outputs/triviaqa-pilot-bundle/source-input/math4995-triviaqa-source.bundle` (ignored by Git). The completed saved run is Kaggle version **361508749**, using scientific source `8336a91175e76c2546afc99b563d0d93151d2fd4`.

The completed launch used a **separate private notebook** in Kaggle, imported this pilot `.ipynb` using the editor's File menu, uploaded the source bundle as a **private dataset** and attached it, then selected T4 x2 and Internet On (only GPU 0 exposed to the model). Do not use the workspace-level import action that automatically created and ran the initial GSM8K version before its inputs were configured. Check cell 4's frozen protocol before Save Version → Save & Run All. Account and persistence UI details are in `../kaggle/KAGGLE_GUIDE.md`; this pilot uses no secret. These setup actions are complete; no further GPU launch is needed for this pilot.

The runner checks all prompts before allocating the model, loads it once, and checkpoints a question only after generation, labeling, original IC capture and tensor hashing succeed. Logical chunks contain five questions; each completed question refreshes `/kaggle/working/triviaqa-debug20.zip`. On ordinary execution errors the `finally` block refreshes that archive. A complete restart verifies source/config/cohort/runtime identity and tensor checksums, skips completed records and allocates no model when none remain. Corruption or identity mismatch stops the run; do not overwrite a manifest to force reuse.

For a new Kaggle VM, attach the previous saved output, copy the complete `triviaqa-debug20` directory into writable `/kaggle/working`, then rerun the same pinned source/environment and command. The GSM8K automatic restore helper specifically recognizes Phase 1.5 manifests, so it must **not** be used to restore this different pilot. Save & Run All uses a fresh VM: attach/copy a prior output first if resuming. Keep the job's `.log` beside the archive, and download both after the saved version finishes. Unsaved local VM files are not durable checkpoints.

## Artifacts, metrics and limits

Each record contains query/source ID/aliases, the separate prompts and tokenizations, greedy answer, frozen binary label, original top-right/naive-average/IC scores, full selected P(YES) grid, weights, layer/token indices, inference timings, generated-token count and measured CUDA allocated/reserved peaks. Tensor files retain selected FP16 states and Yes/No logits, raw margins, probabilities and per-state RMS diagnostics. Original final norm gamma, epsilon and output-head rows are exported as compact context. RMS logging does not divide states or implement any R1/R2/R3 projection; the final returned state is unchanged.

The CPU analyzer reports the three AUROCs and paired, class-stratified query bootstrap percentile 95% intervals (2,000 replicates, seed 4995), including IC minus top-right. Resampling indices are shared across scores. AUROC is null if only one correctness class is observed. These are exploratory, small-sample intervals conditional on observed class counts, not a power calculation or a confirmatory result. Inspect strict-match errors, answer length and ambiguous aliases before proposing a larger baseline protocol; never change labels in place after seeing which score benefits.

The runner is bounded to at most 50 debug queries and refuses other partition roles. It does not create or execute the planned 3,000-query study. Future G requires a prospectively reserved, deduplicated cohort with 500 unlabeled reference / 500 development / 2,000 sealed test, excluding this pilot, all prompt examples and previously inspected author cohorts. A different source split, if needed, must be declared before reservation. No held-out pool was loaded or partitioned for this preparation. The G definitions remain R0/raw, R1/RMS-only, R2/full final RMSNorm and R3/positive layer temperatures, final entry unchanged, held-out R2−R0 as primary. They are unimplemented.

## Validation performed

`validate_offline.py` uses the cached pinned tokenizer and a randomly initialized tiny CPU Phi fixture. It checks all twenty prompt plans/two-example conversations, alias normalization and strict matching, question/ID deduplication, exact original IC parity, known AUROCs/ties/undefined single-class handling, paired bootstrap behavior, checkpoint corruption rejection and the explicit GPU execution switch. Results: `../checks/triviaqa_pilot_preparation_2026-10-23.json`.

Pretrained answer generation and all twenty saved records have now passed independent validation; actual runtime, memory, accuracy and exploratory AUROC are in the [pilot report](PILOT_REPORT_2026-10-23.md). An interrupted GPU restart was not exercised. The original bitwise FP32 RMS-summary validator is not portable to this Mac; `audit_pilot.py` verifies the unchanged stored summaries against FP64 references with explicit tolerances and validates remaining fields separately. Raw records and scientific computation are unchanged. Table 1 reproduction, future held-out partitions and G remain unexecuted.
