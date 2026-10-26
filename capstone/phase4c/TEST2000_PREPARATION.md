# Prepared Qwen test2000 — disabled and separately unauthorized

Development100 passed native and local independent audits. This document prepares the next stage; **do not launch or unseal without separate authorization**. [Disabled notebook](MATH4995_kaggle_qwen_test2000_sealed_PREPARED_v1.ipynb), [preparation receipt](evidence/test_notebook_preparation.json), [development report](REPORT.md).

## Frozen scientific contract

Use the existing `40a3c9b` source bundle and [Phase4B protocol](../phase4b/PROTOCOL_v1.0.md), with analysis lock SHA256 `38415af7fe32a76a61807e79702096cfe8cb2f04700dc17d77b94e4bc98d4826`. No R1/R3, prompt changes, temperatures, alpha sweeps or outcome-dependent selection. R0 versus R2 uses one shared answer/label/FP16 cache, float32 projections and float64 weights; final entry36 remains shared bitwise. Primary contrast is weighted-IC AUROC(R2)−AUROC(R0);10,000 class-stratified paired PCG64(seed4995) bootstrap draws, percentile-linear95% interval,±0.01 margin. Development effect size does not determine continuation. All descriptive diagnostics and tie rules remain predeclared.

The exactly2,000 reserved rows retain SHA256 `4d0d1794dd3c513e1f7b740ca323d944c2f63c2ba7a6da29e66afdca0b2ad899`. Phase4C rechecked bytes only; no test answers were generated and no test outcomes were inspected. Cohort membership/partition and exclusions are unchanged.

## Future private input and UI preparation

After explicit test-capture authorization, use the same private source/development dataset, the complete **extracted and audited development100 capture**, and one private input named `qwen-test2000.jsonl` copied byte-for-byte from the existing reserved local test file. Do not put that input in Git. Do not attach any production private key. No test input upload was performed in Phase4C.

The prepared notebook requires exactly one source bundle, one development input, one compatible development capture and one test input. It audits all100 exposed development records before model allocation. It uses unchanged pinned environment/modeling source and enables GPU0 only. Keep notebook/datasets Private, InternetOn and GPU T4 x2; confirm current free quota. The single-process reservation is not pooled across cards.

Only after the separate authorization change `AUTHORIZED_TEST2000=False` toTrue, import the notebook and use **Save Version → Save & Run All**. Do not execute interactively. No automatic submission or second run is prepared. Estimated load+compute≈11m46s; allow20–30minutes for setup/persistence/capture with substantial provider uncertainty. Measured development reserved memory7.477GiB, hard ceiling<13GiB; hard session limit4h. No quantization or tolerance change is allowed if a gate fails.

## Sealing, integrity and recovery

The unchanged runner validates every query's labels/science before encrypting its complete answer, record and selected tensors in memory with fresh AES256-GCM and an RSA3072-OAEP wrapped key. Only the public key is provided. Durable query directories contain `payload.sealed` and a public hash/binding receipt.80 immutable chunks of25, source/runtime/lock/head/gamma provenance, progress and native logs remain available without viewing outcomes. No metrics/answers/partial test probabilities are printed or analyzed by this notebook.

Download `math4995-qwen-test2000-sealed-v1.zip`, `qwen-test2000-archive-receipt.json`, `qwen-test2000-public-integrity.json`, native logs and saved source/metadata. Independently check full archive SHA/CRC,2,000 expected IDs,80 chunks, bindings, source/model/runtime, absence of plaintext outcomes and analysis-lock identity. **Successful public integrity is not permission to unseal**. A subsequent separately authorized complete unseal must independently validate all scientific records before calculating the locked prospective contrast.

For an interrupted captured batch, attach at most one compatible extracted sealed checkpoint. The runner verifies encrypted receipts and skips committed records; a complete capture uses zero model allocations. It never merges checkpoints or regenerates completed answers. Staging/corruption or identity/runtime/resource discrepancies require review and separately authorized recovery. Available saved artifacts support recovery; hard VM loss before provider capture can destroy uncaptured files. The ordinary-exception `finally` archive is not a live backup guarantee.

## CPU preparation checks

Six code cells compile; disabled launch guard raises before file access; test runner has separate authorization guard and demands successful development audit. The frozen synthetic/public-fixture tests passed again:37×6 mathematics/final invariance, gamma/head/indexing, token context/evaluator/stops, atomic checkpoint overwrite/rebuild/corruption handling, encryption roundtrip using temporary keys, wrong binding/tamper detection and sealed-receipt/chunk validation. No reserved test outcomes or production private key were used. The prepared notebook contains no unseal or outcome-analysis command. Source lock, cohort, margin and bootstrap remain unchanged.

**Current status: scientific/resource GO; awaiting separate authorization and fresh provider quota check. No test GPU inference or unsealing has been launched.**
