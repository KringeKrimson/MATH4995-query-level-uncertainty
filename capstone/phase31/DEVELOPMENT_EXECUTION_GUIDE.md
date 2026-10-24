# Development500 v1 — prepared, execution needs separate approval

The reference 500 job is complete and independently PASS. **Do not rerun it. Do not execute this notebook yet.** Phase 3.1 authorizes preparation only. No development job or upload has occurred, and test 2000 stays sealed.

## After separate development execution approval

The agent can ordinarily perform these steps. No GitHub secret is needed; source is bundled privately.

1. Sign into the existing verified Kaggle account. Upload only `outputs/phase31-development-input/` as a **new private Dataset**. It contains the pinned Git source bundle, byte-identical development500 export and receipt. This new export includes official canonical references/aliases for evaluation; keep it private. Never upload the parent cohort folder or test file. Verify privacy before upload.
2. Create a **new private Notebook**. Choose **File → Import Notebook**, import `capstone/phase31/MATH4995_kaggle_development500_v1.ipynb`. Use **Add Input** to attach that exact private development Dataset. Do not reuse the successful reference notebook or attach its input as a substitute.
3. In **Settings**, choose **GPU T4 x2**, turn **Internet on**. The notebook restricts the process to GPU0, checks exactly one visible T4 and allocates one FP16 Phi model. No paid accelerator, GPU pooling or second model.
4. Keep `RESUME_FROM=''` for the first run. Do not execute interactive cells. Choose **Save Version → Save & Run All (Commit)**; verify GPU in Advanced Settings, name the version with `development500-v1` and the pinned source, and save **one** job. Do not press Save & Run All again while it is running.
5. Wait for **Successful**. Logs must show20 committed development chunks. Download `math4995-g-development-v1.zip`, `development-independent-audit.json` and logs from the saved version's **Output** tab. If the file listing is incomplete, use the single whole-run archive. Do not count the notebook's own PASS as independent validation.
6. The agent must independently verify the downloaded500 records, membership/answers/token continuations/labels, all caches/readouts and invariant final controls, temperatures, source/head/library hashes and20 chunks. Review generation cap/disagreements/saturation diagnostics without modifying saved outputs. Stop before test access or any further experiment.

Cells1–7: (1) source/data/cohort/frozen-temperature checks, (2) isolated successful Python3.11/Torch2.6/cu124/Transformers4.49 environment and one T4 check, (3) optional restore plus archive helper, (4) all 500 tokenizer-only checks, (5) exactly one generation+assessment per missing query, separate CPU validation and failure capture, (6) completion/fixed-temperature checks, (7) complete archive. Run **all seven through the one authorized saved batch job**, not individually and then again as a saved run. The current preparation did not execute GPU cells.

The source commit/bundle/notebook hashes are in `evidence/development_notebook_preparation.json`. Temperature SHA256 is `020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c`. Never change prompts, model, evaluator, generation128/stops, positions, locality/centers or temperatures to make a run pass. A real protocol inconsistency requires a decision, not an ordinary runtime fix.

## Persistence and interruption

All scientific outputs are under `/kaggle/working/math4995-g-development-v1/`. Per-query atomic directories hold hash-bound JSON and tensors; chunks25 are immutable ZIPs with sidecars. Whole-run ZIP captures every committed record/provenance/chunk. An ordinary run/audit exception attempts `math4995-g-development-v1-partial.zip`, including logs and staging, then raises. Staging is evidence, not a valid committed query. No automatic retry occurs.

**Save Version → Save & Run All** runs in Kaggle's batch environment; closing the browser does not terminate it. Outputs are durable when that version captures `/kaggle/working`. `/tmp` model/dependency caches are disposable. Hard VM termination, disk exhaustion or failure before output capture can still lose unsaved files; a partial-archive helper cannot guarantee recovery in those cases. Download captured outputs before attempting recovery. No other storage account is configured.

For a captured interruption, first retain the archive/logs and have the agent inspect them on CPU. Extract the complete/partial archive locally with path/integrity checks; attach the extracted **development-v1 root** as a private Dataset plus the exact original source/development input. Cell3 restores into an empty writable root, automatically selecting one compatible manifest or the explicit `RESUME_FROM` root. It refuses merges and symlinks. The runner verifies exact source/runtime/cohort/data/temperature identity and every saved record before allocating another model. It skips committed queries; completed checkpoints allocate no model. A changed environment/source, corrupt committed query, or uncommitted staging requires review. Do not edit hashes, delete evidence or regenerate a query to bypass the stop.

A safe resumed inference requires review and appropriate authorization; the next job is not granted by an automatic failure or this preparation guide. Neither resumed development GPU inference nor actual hard-failure recovery has been exercised yet. No test 2000 reader/inference option is included.

## Expected result and resource envelope

Exactly500 development records and20 chunks; each record retains raw source/gold aliases, full answer/assessment messages/text/IDs/selected positions, one greedy 128-budget continuation and stop/cap status, one primary/supplementary evaluator record, one FP16 selected-state cache/original YES-NO logits/PYES/IC, four common scientific margin/PYES matrices and scores, immutable temperature identity, timing/memory and tensor checksums. Runtime source/model/generation configuration and active head/final gamma context are saved. Answers/labels/states cannot differ by readout.

Allow one 16 GiB T4, approximately8–10 GiB usable VRAM, **20–45 minutes estimated** including setup, model loading, generation, validation and archives. Actual workload is unmeasured. No held-out efficacy claim or choice of a winning variant follows from notebook completion. The next approval must authorize this development-only job; sealed test evaluation remains a later separate decision.
