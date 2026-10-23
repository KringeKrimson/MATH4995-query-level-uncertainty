# Run the MATH4995 smoke test on Kaggle

Prepared 22 October 2026. This is the primary execution route; `capstone/colab/MATH4995_phase1_smoke.ipynb` is retained unchanged as the fallback. No Kaggle job has been submitted or run during preparation.

**October 23 execution update:** the live Kaggle image uses Python 3.13, and this account has no `GH_TOKEN` secret. The current execution uses the credential-free bundled-source notebook with isolated Python 3.11; follow [BUNDLED_EXECUTION.md](BUNDLED_EXECUTION.md) for setup cells 1–2. The original workflow below is preserved, including the shared cells 3–7, result inspection, PASS criteria and recovery procedure. Actual run status is recorded separately in `../checks/kaggle_execution_attempt_2026-10-23.json`; preparation checks alone do not establish GPU success.

## What you will run

Upload **`MATH4995_kaggle_dual_smoke.ipynb`** from this folder. It calls the tested Phase 1.5 inference pipeline without editing it: exactly ten bundled GSM8K questions, both `CURRENT_CODE_BEHAVIOR` and `PAPER_REFERENCE_BEHAVIOR`, one shared pinned Phi-3-mini-4k-instruct model in FP16, batch size one. All original checks, hidden-state captures, probabilities and numerical comparisons remain enabled.

This is a debugging cohort, not the Phi–TriviaQA reproduction or Extension G. The detailed October 14 research plan is preserved separately; see `../RESEARCH_DIRECTION_STATUS.md`. No normalization variants or calibration experiments run here.

## 1. Account verification

1. Go to [Kaggle](https://www.kaggle.com/), sign in or register, and complete email verification if requested.
2. Open your profile menu → **Settings** (account page: [kaggle.com/settings](https://www.kaggle.com/settings)). Find **Phone Verification**, choose the verification action, enter your own phone number, and complete the SMS code yourself. Kaggle staff identifies phone verification as a requirement for GPU access. If verification is blocked, use [Kaggle's phone-verification support](https://www.kaggle.com/contact#/account/activate/phone); this cannot be completed by the notebook. Do not create alternate accounts to bypass restrictions. [Kaggle staff explanation](https://www.kaggle.com/discussions/product-feedback/202584).
3. Any additional account-verification prompt shown by Kaggle must also be completed by you. This guide does not assume every account has identical entitlements or available quota.

## 2. Create a private notebook and import the prepared file

1. Download/open the supplied `.ipynb` from the capstone files on your computer.
2. On Kaggle click **Create → New Notebook** (also accessible through **Code → New Notebook**).
3. In the editor choose **File → Import Notebook → Upload**, select `MATH4995_kaggle_dual_smoke.ipynb`, and import it. Download/upload is the simplest route for this private GitHub project; you do not need to grant Kaggle a broad GitHub integration.
4. Rename it, for example, **MATH4995 Phi3 dual-mode smoke**. Keep notebook visibility **Private**; check the Share/visibility control before saving. [Notebook editor documentation](https://www.kaggle.com/docs/notebooks), [import instructions](https://www.kaggle.com/getting-started/400301).

## 3. Select GPU and Internet before running cells

1. Open the notebook's **Settings / Notebook options** pane. If collapsed, use the settings control in the editor.
2. Set **Accelerator → GPU T4 ×2** when that is the offered T4 configuration. If the UI offers a single T4 option, it is also sufficient. Do not choose TPU. GPU availability and your displayed quota can vary; if T4 is unavailable, wait or use the Colab fallback instead of changing the experiment.
3. Set **Internet → On**. GitHub cloning, package installation and downloading the pinned model require it.
4. Changing accelerator can restart the session, so make these settings before executing any cells. If offered, keep a fixed environment/image version once the first run works; note the image version shown in the saved version's Logs/Environment for later resumes.

Kaggle's T4 option can allocate two GPUs, but this notebook uses **only GPU 0**, via `CUDA_VISIBLE_DEVICES=0` plus the existing `device_map='cuda:0'`. Each T4 has its own memory; two devices do not provide a single pooled 32 GB allocation. The preflight requires one visible T4 with at least 14 GiB actual device memory (nominal 16 GB). The previous 9–12 GiB estimate remains an estimate until measured. [Current Kaggle accelerator identifiers](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-push).

The source checkout, virtual environment and model cache are placed under `/tmp`, outside saved outputs. Package pins match the tested scientific stack; Kaggle's own CUDA PyTorch is inherited and its exact version is recorded. The notebook stops on an incompatible Python version instead of silently replacing the pins. [Kaggle Internet/package settings](https://www.kaggle.com/docs/notebooks).

## 4. Give this notebook read-only access to the private GitHub repository

If you already have a suitable unexpired fine-grained GitHub token from Colab, reuse it; you still need to add it to Kaggle Secrets. Otherwise:

1. On GitHub open profile → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
2. Set resource owner **KringeKrimson**, repository access **Only select repositories**, and select **MATH4995-query-level-uncertainty**.
3. Under **Repository permissions**, set **Contents: Read-only**. Metadata read access is normally included. Give the token a reasonable expiry and generate it.
4. In the Kaggle notebook choose **Add-ons → Secrets → Add a new secret**. Set **Label = `GH_TOKEN`**, paste the token into **Value**, and save.
5. Enable/attach that secret for this notebook using its checkbox/toggle. Close the dialog. Do not paste the token into a code cell, this chat, a dataset, or a screenshot.

The notebook uses Kaggle's `UserSecretsClient`. Authentication is passed only in a child process environment; it is not embedded in the clone URL or saved Git config. The checkout is pinned to an immutable commit rather than following a moving branch. If an organization requires approval for the token, that is a manual account-permission action. [Official Kaggle Secrets instructions and API](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#using-secrets-in-kernels), [Kaggle Secrets feature announcement](https://www.kaggle.com/discussions/product-feedback/114053).

## 5. Start the first run exactly once

For a fresh run leave **`RESUME_FROM = ''`** in cell 1. No dataset needs attaching: the ten GSM8K questions and saved reference matrices are bundled in the private checkout.

**Recommended:** after importing, enabling settings and attaching the secret, click **Save Version** at the top right → select **Save & Run All** → enter a version note such as `First 10-question dual-mode smoke` → confirm **Save**. Kaggle runs all seven numbered code cells in a fresh background session. You can follow progress in the saved version's **Logs**. Do not first execute all seven interactively and then choose Save & Run All unless you deliberately want a second clean execution. [Save Version behavior](https://www.kaggle.com/docs/notebooks), [Kaggle staff on saved-run logs](https://www.kaggle.com/product-feedback/173801).

If you prefer interactive debugging, run the seven code cells in order using each cell's Run button/Shift+Enter:

| Cell | Action |
|---|---|
| 1 | Private GitHub checkout at the pinned revision; paths and optional resume source |
| 2 | Isolated dependency install and single-T4 preflight; no model inference |
| 3 | Restore an attached prior checkpoint into writable output storage |
| 4 | Tokenizer/config-only audit and CPU replay of ten saved reference records |
| 5 | **Only pretrained inference cell:** both modes, one shared model load; checkpoints and compact readout context |
| 6 | CPU comparison table, probability heatmaps, difference heatmap and diagnostics |
| 7 | Check final verdict, display the report and finalize the download archive |

Allow roughly **15–25 minutes for a first session** as an unmeasured planning allowance, largely installation/model download. Exact time depends on the Kaggle image, network, GPU availability and artifact writes; logs/manifests record observed timings. Do not use this estimate to infer measured model performance.

## 6. Inspect and download results

After a successful saved run, open its viewer and **Output** tab/pane. Look for:

```text
/kaggle/working/
  math4995-checkpoint.zip
  math4995/
    execution_status.json
    inference.log
    mode_audit.json
    reference_replay_n10.json
    run/
      manifest.json
      CURRENT_CODE_BEHAVIOR/sample_000.json + sample_000.pt ... sample_009.*
      PAPER_REFERENCE_BEHAVIOR/sample_000.json + sample_000.pt ... sample_009.*
      sample_000_comparison.json ... sample_009_comparison.json
      summary.json
    analysis/
      diagnostics.json
      comparison.csv
      analysis.html
      average_current.csv
      average_reference.csv
      difference_reference_minus_current.csv
    provenance/
      source_manifest.json
      runtime.json
      source/...
      readout_context/weights.safetensors + context.json + model/tokenizer config
```

1. Download **`math4995-checkpoint.zip`** using the output file's download action (or its FileLink in cell 7 while interactive).
2. Unzip it on your computer. Open `math4995/analysis/analysis.html` in a browser for the comparison/heatmaps; it needs no Internet. Open `comparison.csv` in a spreadsheet viewer. It is fine if Kaggle does not render standalone HTML in its Output pane; cell 7 also displays the report.
3. Inspect `analysis/diagnostics.json` and `execution_status.json`. Both should report **`GPU_SMOKE_PASS`** after cell 7. Individual differences are **REFERENCE minus CURRENT**; unmatched current token offset −3 is masked/N/A.
4. Retain the whole zip, especially the `run/*.pt` tensors, not just screenshots or CSVs. The existing tensors preserve selected hidden states and original-dtype Yes/No logits. Compact context adds original norm/head parameters and epsilon for later authorized replay without computing an extension now.

Only the explicit artifact folder is archived. It does not include the multi-GB model cache, virtual environment, `.git`, or secret values. Expected data volume is on the order of tens of MB, not a full-model download. Downloadable saved outputs are a distinct Kaggle feature from displayed cell outputs. [Kaggle staff on output files](https://www.kaggle.com/product-feedback/533289), [official output retrieval support](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-output).

## 7. What is preserved, and how to resume

**Working files:** each mode completes with tensor/JSON files and checksums. The wrapper refreshes the zip after each completed mode and on a normal process error. This supports recovery if files remain available, but does not create external durable storage by itself.

**Saved versions:** Save & Run All creates a new clean session and then a version containing its code/logs/output. It does not read unsaved files from your interactive session. A successfully saved version and a downloaded archive are the preferred durable checkpoints. A failed/aborted job may expose partial outputs; inspect rather than assuming it did.

**Quick Save:** for an interactive run, open Save Version → Quick Save → Advanced Options and explicitly select the option to save output files (the exact label may be “Save output” / “Always save output”). Confirm the version's Output includes the zip **before stopping the interactive session**. A code-only Quick Save is not an artifact backup. [Kaggle staff clarification](https://www.kaggle.com/product-feedback/533289).

**Session persistence:** if Settings offers **Persistence → Files only**, it can preserve interactive working files across normal restarts. It is best-effort and separate from Save Version. Do not rely on it for crashes, GPU memory, a separate saved run or long-term backup. [Kaggle staff persistence limitations](https://www.kaggle.com/discussions/product-feedback/355440).

To resume in a new session or fresh saved version:

1. If the old files still exist in this interactive session, rerun cells 1–7; existing writable results are retained. The original runner verifies source/config/package identities and per-file checksums, then skips completed mode runs.
2. Otherwise, in the editor's **Input / Add Input** pane choose **Notebook Output**, search for your earlier saved notebook/version, and attach it. If that entry is unavailable, create a **private Kaggle Dataset** from the **unzipped** downloaded `math4995` folder, then attach that dataset. A Kaggle dataset containing only an unexpanded zip is not auto-restored: upload the expanded folder, or explicitly extract it into a private dataset first.
3. Attached files appear read-only under `/kaggle/input/<source>/...`. Expand the input tree and locate the folder containing `run/manifest.json`.
4. Leave `RESUME_FROM=''` if there is exactly one attached ten-question run. The notebook finds it automatically. If several are attached, set `RESUME_FROM` to the full **run-folder** path, for example `/kaggle/input/previous-smoke/math4995/run` (actual paths may include a notebooks/datasets prefix).
5. Run cells 1–7 again or launch Save & Run All. Cell 3 copies the selected run to `/kaggle/working/math4995/run`; `/kaggle/input` is never modified. The notebook restores compact context too if it was saved.
6. Use the same pinned source, model config, package versions and Kaggle image/PyTorch version. If the manifest rejects a mismatch, stop and report it; do not edit the manifest to force reuse. For a deliberate new configuration choose a new BASE/archive path and retain the old checkpoint separately.
7. If neither an old saved version, working files nor a downloaded checkpoint survived, there is nothing to resume. Restart the ten-question smoke test; do not claim lost samples are still cached.

If you already completed the run interactively and need Save & Run All to reuse it, first save/download its outputs, attach them as an input, and use the restore path. Without that input, Save & Run All will recompute in its clean session. [Kaggle staff explanation of clean runs versus persistence](https://www.kaggle.com/discussions/product-feedback/532308).

## PASS, failure and next action

PASS requires ten identical paired questions / twenty mode records, the expected 33 returned states, selected matrices **33×2 / 33×3**, correct Yes/No decoding, finite probabilities in [0,1], normalized original attenuation weights, checksum and identity checks, and reconstructed IC within `1e-12`. Cell 7 additionally requires compact readout provenance. Different scores between modes are expected; review flags are not numerical failures. `CPU_PIPELINE_PASS_ONLY` never counts as a pretrained GPU PASS.

For download/authentication/verification errors, a wrong GPU, OOM, a failed check or incomplete output, retain `inference.log`, `execution_status.json` and the checkpoint if available, and report them before changing pins or inputs. In particular, do not quantize, truncate questions, pool GPUs, change the mode definitions, or weaken a check to obtain a pass.

The next action after a genuine GPU PASS is to review these diagnostic artifacts. Phi–TriviaQA reproduction and the held-out G study require a separate agreed protocol. Neither is launched by this notebook.
