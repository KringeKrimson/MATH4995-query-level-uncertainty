# Prepared private Qwen development100 — execution guide

**Preparation only, 26 October 2026. Do not start a pretrained run until a separate explicit authorization.** [Notebook](MATH4995_kaggle_qwen_development100_v1.ipynb). All code cells are unexecuted and the launch switch defaults toFalse. The notebook is local and has not been uploaded/submitted to Kaggle by this preparation.

## What is prepared

The notebook runs the frozen100 development IDs, one FP16 Qwen model allocation for an incomplete session and R0/R2 from the same answer/assessment cache. It audits the first ten before query11, then finishes100 subject to numerical and resource gates. There is no test payload, test command, private decryption key, model-weight bundle or automatic second job in the notebook.

Private local upload directory: `outputs/qwen-development100-input-v1/`. Its prepared payload is `math4995-qwen-development100-source.bundle` plus `qwen-development100.jsonl` and an input receipt. The bundle is committed private capstone source/history, not pretrained model weights. [Notebook preparation receipt](evidence/notebook_preparation.json) pins source commit, bundle/data/cohort/analysis-lock/notebook hashes. This offline bundle approach needs **no GitHub token, Kaggle Secret or Colab Drive mount**. The model/tokenizer are public and ungated at the pinned revision.

## Exact future UI sequence, after authorization

1. Sign into the existing Kaggle account. If GPU controls are unavailable, complete Kaggle's requested account/phone verification manually; never share codes in chat. Availability/quota is checked at execution time, not assumed from earlier runs.
2. Create a **private dataset** from the prepared development input directory. Confirm visibility is Private before uploading the private source bundle and development rows. Never select `outputs/qwen-cohort-v1/sealed/`, its `keys/` folder or any model cache. The current preparation has not exported this payload to Kaggle.
3. Create a notebook and use **File → Import Notebook** (or the notebook upload/import control) to import `MATH4995_kaggle_qwen_development100_v1.ipynb`. Set notebook visibility **Private**. Add the private development dataset through **Add Input**. Do not add the test dataset.
4. In notebook/session settings select **GPU T4 x2** and **Internet On**. The process explicitly exposes **GPU0 only**; two cards do not share VRAM. Leave other execution settings consistent with the previous validated Kaggle environment. The notebook creates its own pinned Python3.11.13/Torch2.6.0+cu124 environment.
5. Only after the separate launch authorization, set `AUTHORIZED_DEVELOPMENT100=True` in the first code cell. This is the sole launch switch; scientific source, input IDs and settings remain pinned. Leave `RESUME_FROM=''` for a fresh run.
6. Select **Save Version → Save & Run All**. Do not use interactive Run All or manually run the inference cell. The notebook requires Kaggle's native Batch run type. One saved job performs all cells unattended; no manual pause is needed after the first10 because the independent mathematical/evaluator/checkpoint gate is built in.
7. Follow the saved version's status. A browser disconnect does not stop a submitted batch. Completion requires100 records,4 chunks, an independent artifact-audit PASS, resource-gate PASS, and exploratory analysis. A scientific or resource failure stops and preserves available records; do not change settings, retry answers or choose another model to improve results.
8. In the completed saved version's **Output** view inspect/download `math4995-qwen-development100-v1.zip`, its archive receipt, `qwen-development100-independent-audit.json`, `qwen-development100-analysis/`, and native logs/saved-version metadata. Keep the whole output private. Download all outputs where possible; the analysis/audit files also exist outside the raw ZIP.

## Preservation and interrupted runs

The notebook writes atomic per-query directories and immutable bounded chunks of25 under `/kaggle/working/math4995-qwen-development100-v1/`. Each includes raw question, exact prompts/IDs/offsets, generated answer/tokens, automatic labels, native/scientific scores, selected states/logits/margins/probabilities, RMS, head/gamma/model/source identity and timing/memory. The explicit archive is rebuilt on normal completion and in a `finally` block after ordinary Python failures. The notebook retains staging for review rather than silently discarding a partially computed query.

Save Version captures `/kaggle/working` outputs when Kaggle preserves the version's artifacts. This is durable after successful capture; it is **not live cloud synchronization**. A hard VM/session loss before output capture can destroy unsaved files. Failed-version output availability must be checked, not promised. Chunks/atomic commits support recovery from captured partial outputs but cannot recover files the provider never retained.

For a captured interrupted run, first verify the archive receipt/hash and saved native/source/runtime identity locally. Attach the single compatible **extracted output folder** as a private input, together with the identical prepared source/development input. The notebook locates one matching manifest or uses an explicit `RESUME_FROM` folder; it never merges two checkpoints. The runner validates each completed answer/state/label/readout before any new inference and never regenerates a completed record. Complete100 checkpoints require CPU audit only, with **zero new model allocations**. A missing chunk sidecar can be rebuilt from validated committed records without inference. Staging/corruption, a mismatched lock/runtime/model or resource failure requires review and a separately authorized recovery, not an automatic rerun.

## Gates and estimated resources

One visible T4, FP16 weights; estimated working allocation8–11GiB, **not yet measured on pretrained Qwen**. Gate reserved memory<13GiB. At first10 and subsequent development records extrapolate `total model-loading seconds +1.2×2000×mean complete-query compute seconds`, requiring≤4hours. Loading and query allocated/reserved peaks are saved. No quantization, model substitution or relaxed numerical tolerance is permitted on failure. Internet/setup/transfer time is additional to that computational extrapolation; available Kaggle quota must be checked before launch.

Allow roughly10–30minutes for the first development session including setup/download, with wide unmeasured uncertainty;100 generation/assessment queries may take only part of it. Future test timing is decided from actual development measurements, not this estimate. Download/source/setup latency and free-resource availability can dominate.

## Test boundary

Test2000 remains separately unauthorized after development. Its future runner requires an independently successful100-query development artifact and an explicit test flag. It encrypts outcomes before durable writes with the already frozen analysis-lock/public-key binding. Only counts/hashes/chunk receipts are public during capture. A future full public-integrity audit must pass before any separately authorized unseal/scientific/statistical analysis. No private key is supplied to Kaggle; no partial test outcomes can select settings or sample size.

There are **no required authentication/UI actions for this completed local preparation**. The UI steps above become relevant only for a later authorized run. An agent can perform ordinary upload/import steps then; account verification or license/account decisions genuinely requiring the account holder remain manual.
