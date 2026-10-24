# Sealed test2000 workflow — prepared only

**Do not run or unseal now.** Phase 3.2 authorized development500 and preparation of this final-test workflow. Development independently passed; no actual reserved test question/reference/outcome was opened during preparation. The existing reference/development experiments must not be rerun.

The next user instruction must authorize the test capture and any subsequent unsealing/analysis. One explicit instruction may authorize both in the stated order; the workflow does not require extra human confirmations for ordinary authorized steps. Current flags remain false. No manual account action is needed now.

## Frozen scientific and analysis lock

[Protocol](test_workflow/protocol_v1.json), [code/analysis lock](test_workflow/code_analysis_lock_v1.json), [CPU validation](evidence/sealed_test_cpu_validation.json). Exactly the reserved 2,000 sealed-test IDs, no substitution/size change. Identical pinned Phi revision/FP16/eager backbone, answer/assessment prompts/examples, greedy128/stops, full-answer canonical ROUGE-L F1>0.3 primary target, supplementary aliases/token-F1, three positions/33 returned entries and locality1. Same answer/label/state cache across R0–R3; final returned state never renormalized. Original FP16 branch stays separate. Immutable reference temperature SHA256 `020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c`.

Primary held-out AUROC(R2 IC)−AUROC(R0 IC),10,000 paired correctness-class-stratified query bootstrap draws, PCG64 seed 4995, percentile95% interval, fixed n=2,000 and practical margin±0.01. Zero exclusion is reported separately from practical relevance; intervals touching/overlapping practical boundaries are unresolved. One-class outcomes yield undefined AUROC without replacement. Top25% coverage uses k=500 and the original SHA256(seed+':'+ID) tie rule. Secondary analyses stay descriptive; no winner/temperature/prompt/threshold selection or sample extension.

The separate wrapper reuses the frozen original scorer, `development.readout_cache` and unchanged development numerical/evaluator validator. A transient metadata copy adapts only that validator's hard-coded development-role assertion; outer test membership/role gates remain strict. No scientific values, states or labels change. All 500 already exposed development caches passed this adapter; the authors' code and existing development/reference modules remain unchanged.

## What is prepared, and what is deliberately absent

- Notebook: `capstone/phase32/MATH4995_kaggle_test2000_sealed_v1.ipynb` (all 7 code cells unexecuted).
- Source-only local private folder: `outputs/phase32-test-source-input/`; pinned source Git bundle and receipt, **no raw test export**. Pins are in `evidence/test_notebook_preparation.json`.
- Public encryption key: `test_workflow/public_key_v1.pem`, included in source.
- Offline/private decryption key: `outputs/phase32-test-seal/private_key_v1.pem`, ignored, mode600 in a mode700 directory. **Never upload it or its parent folder to Kaggle/Git. Retain it privately; it is necessary to recover encrypted outputs.** No private-key material is printed in reports.
- No new test Dataset or Notebook/job has been created on Kaggle; no test data has been copied/exported/uploaded. The test's expected file checksum comes from existing reservation metadata, not a new content read.

## Exact future Kaggle steps after authorization

The agent can ordinarily perform all steps autonomously.

1. Create a new private input folder containing only the pinned source bundle/receipt and the byte-identical reserved raw test export named `reserved-test-input.jsonl`. The actual source export must be read/copied only after the new authorization. Check its frozen reservation checksum. Do not include the offline private key. Upload that specific folder as a **new private Kaggle Dataset** and verify privacy.
2. In the existing verified Kaggle account, create a **new private Notebook**, choose **File → Import Notebook**, import the prepared sealed-test `.ipynb`, and use **Add Input** to attach only the new exact source/test Dataset. Do not edit or reuse the successful development notebook/version.
3. Set **Settings → Accelerator → GPU T4 x2**, **Internet on**. The isolated successful Python3.11.13/Torch2.6.0+cu124/Transformers4.49 stack is reused; only GPU0 is visible. Cryptography50.0.2 is added solely for output storage. No second model, VRAM pooling or paid resource.
4. Keep `RESUME_FROM=''` for the first capture. Do not execute interactive cells. Use **Save Version → Save & Run All (Commit)** once, verify the advanced GPU option and give the version a source-identifying name. Record the version URL before monitoring it. A browser disconnect does not justify another submission.
5. After the saved batch job completes, download `math4995-g-test2000-sealed-v1.zip`, logs and public capture reports. Independently verify archive/path safety, source/key/temperature/analysis lock,2,000 encrypted record receipts and 80 chunk manifests. This verifies **capture integrity**, not the hidden scientific outcomes. Do not infer test efficacy from capture completion.
6. Stop unless the user's instruction also authorizes unsealing/analysis. With that authorization, run local unsealing using the offline key, validate every decoded record/cache/prompt/label/readout under the unchanged lock, then run the frozen primary/secondary analysis. If scientific validation fails, stop and preserve evidence; do not adjust tolerances or replace queries. No performance inspection occurs before the full scientific validation receipt.

The notebook's cells are:1 source/data/public-key/analysis checksum checks;2 isolated stack/T4 and encryption dependency;3 compatible encrypted restore/archive helpers;4 metadata-only lock preflight and tokenizer/config download;5 authorized2000 capture;6 public ciphertext integrity;7 encrypted archive and stop. The runtime performs token/context checks inside the separately authorized test action, before model allocation; preparation performed no test tokenization.

## Automated sealing and its scope

Before a query checkpoint reaches disk, JSON and tensors are serialized/compressed in memory, encrypted using a new AES256-GCM key/96-bit nonce, with that key wrapped by RSA3072 OAEP-SHA256. The authenticated header binds query ID, run identity and analysis-lock hash. Atomic directories contain only encrypted payload and public integrity receipt; chunks of 25 have immutable receipt manifests. No per-query answer, correctness label, confidence or test AUROC is logged in plaintext. The GPU process necessarily handles the authorized test input/output in memory; sealing protects saved outcome artifacts and accidental inspection, not confidentiality from the execution provider. The future raw input Dataset must remain private and procedurally uninspected.

Kaggle receives only the public key. It can validate record-file hashes and binding headers but **cannot independently re-audit encrypted scientific contents**. That audit is deliberately deferred to an authorized local unseal. A complete capture reports `SEALED_TEST2000_PUBLIC_INTEGRITY_PASS_PENDING_AUTHORIZED_UNSEAL`, never scientific test PASS. The unseal and analysis CLI entry points fail before data/private-key access without their explicit authorization flags and valid finalized code/analysis lock.

Example commands for a later explicitly authorized local review:

```sh
.venv/bin/python capstone/phase32/test_workflow/runner.py public-audit --out <captured-encrypted-root>
.venv/bin/python capstone/phase32/test_workflow/runner.py unseal --out <captured-encrypted-root> --private-key outputs/phase32-test-seal/private_key_v1.pem --unsealed-out <new-private-unsealed-root> --authorize-unseal-results
.venv/bin/python capstone/phase32/test_workflow/test_statistics.py --unsealed <validated-unsealed-root> --out <private-test-analysis-root> --authorize-test-analysis
```

These unseal/analysis commands have **not** been run against actual test data. CPU tests used exposed development caches and synthetic ciphertext only. Do not rerun `finalize_lock.py`, edit hashes or change the code/analysis lock to bypass a failed guard; any substantive methodological change requires a new decision before test authorization.

## Checkpoints, recovery and resource estimate

Per-query encrypted commits and 80 immutable chunk manifests support skipping verified committed queries. A complete encrypted checkpoint exits without model allocation. Restore a safely extracted captured root into an empty writable output with the exact same source/data/key/temperature/analysis/runtime identity; no merging or symlinks. The notebook finds one compatible root or uses `RESUME_FROM`. Corrupt committed data or uncommitted staging requires review, with no silent deletion/regeneration or automatic GPU retry. Public resume checks cannot substitute for the later private scientific audit.

Saved-version output captures `/kaggle/working` when capture succeeds. Ordinary exceptions attempt an encrypted partial archive; hard VM termination before capture can still lose unsaved data. Per-query atomicity does not create external replication. Model/dependency caches are disposable `/tmp` files. Preserve/download the captured archive and logs before attempting recovery. The complete development/reference archives are already independently durable; do not rerun them.

Estimate: one 16 GiB T4; about8–10 GiB at development-like lengths; **allow30–60 minutes** for 2,000 generations+assessments, encryption, setup and I/O. Actual sealed-test workload is unknown and was not inspected. Expected encrypted payload order1.2GB plus final archive, within Kaggle working-output allowance; capture actual sizes/runtime/memory. If context/resource checks fail, preserve evidence and stop rather than truncate, substitute or retune.

**Current recommendation: GO for a newly authorized fixed-protocol lexical-target test. Execution and unsealing are not authorized by preparation.** No held-out finding or final-test GPU PASS is claimed. The development interval remains inconclusive, and lexical-label limitations remain part of the final interpretation.

The prepared source commit is `1a293cc1d8efb645d5d4d74987db909cc6929718`; the notebook receipt pins its11,111,964-byte source-only bundle and all public lock hashes. Notebook CPU fixtures passed without executing GPU/unseal cells or reading the actual reserved test input.
