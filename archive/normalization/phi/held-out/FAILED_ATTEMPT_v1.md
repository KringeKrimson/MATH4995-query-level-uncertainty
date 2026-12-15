# Phase 3.3 — execution attempt and ingestion blocker

**Historical failure report.** The user subsequently explicitly approved the proposed reader fix, a transparently versioned lock/notebook and one recovery submission. That correction is committed in `327dfd8`; recovery notebook `c9f8c31` runs as Kaggle saved version361691382. The findings below describe the original pre-inference failure, not the recovery's eventual result. No result is inferred from recovery submission.

24 October 2026, Hong Kong. **Execution FAIL before model loading or test inference. No held-out scientific result exists.**

The single authorized saved submission is [private Kaggle version 361687544](https://www.kaggle.com/code/sushobhanrai/math4995-g-test2000-sealed-v1?scriptVersionId=361687544), version 1, created with Save Version → Save & Run All. No interactive cell run or automatic retry occurred. Reference500, development500 and previous debugging jobs were not rerun.

## Verified findings

All 25 source files in the requested immutable code/analysis lock matched before submission. The cohort, reserved test input, reference temperatures, public key, notebook and source bundle matched preparation receipts. The private key remained protected locally. The new private input Dataset contains only the pinned Git bundle, input receipt and byte-identical reserved test input. Kaggle metadata confirms a private notebook, the exact private Dataset, Internet enabled and T4 GPU execution. All seven saved code cells match the prepared notebook exactly.

Runtime setup and metadata-only preflight completed. The capture process then failed inside `read_authorized_rows` → `w.read_jsonl`, before manifest creation, model loading, generation or assessment. The exception is `JSONDecodeError: Unterminated string starting at: line 1 column 274 (char 273)`.

| Measure | Observed result |
|---|---|
| Kaggle saved status | ERROR |
| Wall time displayed at failure | 3 minutes 19 seconds; setup/ingestion only |
| Pretrained model allocations | 0 |
| Model loading / inference time | Not measured; model loading was not reached |
| Model peak GPU memory | Not measured |
| Completed encrypted records / chunks | 0 / 0, expected 2,000 / 80 |
| Generated answers / correctness labels / confidence scores | None |
| Test outcomes unsealed | None |
| Primary or secondary outcome analysis | Not run |
| AUROCs / R2−R0 interval / practical-margin conclusion | Unavailable; no outcome evidence |

The failure partial archive is only **2,272 bytes**, containing `inference.log` alone. Its SHA-256 is `3fdbc5414c6b00a413790e0800091e470dec1aa96aa572564a397a6252f22556`. Archive path, duplicate-member and CRC checks passed. No manifest, encrypted record or chunk exists; there are no completed checkpoints to recover. The log and pinned call order establish that failure preceded any model allocation. This is an operational failure, not a failed scientific hypothesis or negative AUROC result. Notebook completion or successful setup is not scientific PASS.

## Root cause and concrete proposed correction

The immutable reserved export is valid physical-newline JSONL. One question, at zero-based reserved index **1600**, contains four literal **U+0085 NEXT LINE** characters inside its JSON string. Python `str.splitlines()` recognizes those characters as line separators. The existing capstone reader consequently produces 2,004 fragments from 2,000 actual JSON records, splitting a valid string. The input checksum is correct; there is no evidence of upload corruption or substituted data. No question text, gold references or outcomes are reproduced in this report.

The exact unapplied [one-line patch](physical_newline_reader_proposal.patch) changes only the capstone transport reader:

```diff
-    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
+    return [json.loads(s) for s in Path(path).read_text().split('\n') if s.strip()]
```

This preserves the literal Unicode characters inside the question. It does not strip or replace them, rewrite the raw input, change prompts, substitute a query or adjust any scientific setting. The affected file is `capstone/triviaqa/workflow.py`, a separate capstone pipeline file; the authors' source is unchanged.

[CPU evidence](evidence/reader_fix_cpu_validation.json) verifies:

- Exactly 2,000 complete objects under physical-newline parsing and an independent sequential JSON raw-decoder; objects agree exactly.
- Every reserved source ID, partition/component field and question hash matches the manifest.
- All 2,000 frozen answer/assessment prompt plans and token IDs agree between the two independent parsers.
- Assessment lengths 93–322 tokens; maximum answer input 311 tokens; no context truncation is needed with the fixed 128-token generation budget.
- Parsing of the previously exposed reference500 and development500 inputs is unchanged.
- Original source/analysis lock, input bytes, source bundle, scientific code, temperatures and saved prior artifacts remain unchanged. The patch has **not** been applied.

## Required decision

The parser is inside the user's explicitly immutable source lock. A transparent amendment would therefore need a new source/ingestion-lock and notebook revision, preserving the original lock and failed version as evidence. The current prepared notebook cannot run this input under the unchanged reader, and silently bypassing the hash guard or changing input bytes would violate the freeze.

**Approve the validated one-line reader correction, a versioned source-lock/notebook amendment and one recovery submission with the exact same 2,000 input bytes and all scientific/analysis settings unchanged.** No new account, credential, license, financial or manual Kaggle action is currently needed. Until this decision, the recommendation is **NO-GO for another submission or unsealing**. There are no scientific outcomes to unseal.

The user was asked this specific decision after the concrete patch and CPU validation were ready. The original guide explicitly forbids editing hashes or the code/analysis lock to bypass a failed guard. This is why the agent stopped instead of silently revising the frozen pipeline. It is not an outcome-dependent scientific choice; no model outputs exist.

## Preserved artifacts and remaining execution

Durable local root: `outputs/phase33-execution-2026-10-24/`. Failed-version directory: `gpu-version-361687544/`, containing the partial ZIP, full Kaggle log, saved source notebook and kernel metadata, submission receipt, extracted failure log and integrity receipt. Browser evidence is `kaggle-running.png` and `kaggle-failed-before-inference.png`. Raw source/input and the private decryption key remain ignored and local; none is committed.

The methods and provenance appendix is [METHODS_AND_PROVENANCE.md](METHODS_AND_PROVENANCE.md). Additional CPU audit/figure code was checkpointed **before outcome access**, commit `807ea20`; its [CPU evidence](evidence/pre_outcome_cpu_validation.json) records compile checks, fail-closed authorization, undefined-metric handling and independent bootstrap fixture replay. The frozen primary analysis and all scientific source hashes remain unchanged. These supplementary scripts have not been run on actual test outcomes; final figures, abstract, effect interpretation and conclusions cannot honestly be produced yet.

After approval and transparent versioning: submit one corrected-ingestion saved capture; validate all 2,000 ciphertext records/80 chunks and provenance before local unseal; validate all decoded scientific contents under unchanged tolerances; run the locked 10,000-draw paired analysis and independent replay; produce the pre-specified descriptive figures and research-results package. No fallback D, new variants, new dataset/model, sample replacement or outcome-seeking repeat is proposed. Expected successful workload remains one 16 GiB T4 with roughly 8–10 GiB model-run memory and 30–60 minutes including setup/I/O; the failed setup is not a measurement of that future workload.

The primary question and planned ±0.01 interpretation remain unchanged. Development results remain descriptive and cannot stand in for the unavailable held-out result. Completing the capture/audit/analysis is still required before drafting a results-based final abstract and presentation.
