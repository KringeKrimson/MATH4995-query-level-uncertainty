# Credential-free execution on the October 2026 Kaggle image

The October 23 execution uses `MATH4995_kaggle_bundled_smoke.ipynb`. The original GitHub-Secrets notebook and Colab fallback remain intact.

Two setup issues were found before pretrained inference: Kaggle's initial imported version stopped because `GH_TOKEN` was absent, and the observed Kaggle base image uses Python 3.13.15, outside the prepared scientific stack's supported range. The alternate notebook changes only numbered setup cells 1–2. Execution/restore/audit/analysis cells 3–7 are byte-identical to the original notebook.

## Private source input

The private Kaggle dataset **MATH4995 source 3a09e26** contains a Git bundle of committed source, without local Git credentials, configuration, model cache or environment. It is attached to the private notebook. No GitHub token is required by this variant.

- Repository commit: `3a09e266c1c72f324048e34f4d5e74b2e13c9b52`.
- Bundle filename: `math4995-source.bundle`.
- Bundle SHA-256: `798b2e8a118c9bc16782a1d895fdc125e0020ee77701aa1a5fb0a5e98da8c575`.
- Local copy: `outputs/kaggle-execution-2026-10-23/source-input/math4995-source.bundle` (ignored by Git).

Cell 1 requires exactly one attached bundle, verifies its SHA-256, clones it locally and explicitly checks out the pinned commit. It does not follow a moving branch. Recreating a bundle may produce different bytes; retain the original bundle for this notebook rather than changing its checksum without review.

## Isolated environment

Cell 2 installs `uv==0.9.26` from PyPI, creates an isolated managed Python **3.11.13**, installs **PyTorch 2.6.0 with CUDA 12.4** from the official PyTorch wheel index, then installs the unchanged scientific requirements. It does not inherit Kaggle's Python 3.13 packages. The preflight requires the tested Transformers 4.49.0 and NumPy 1.26.4, one visible CUDA device, and a T4 with at least 14 GiB memory.

This replaces setup assumptions only. FP16, the exact model/tokenizer revisions, ten questions, both prompt modes, original output-head projection and IC aggregation remain unchanged. No pretrained CPU inference is used as a substitute.

## Start and recover

In the private notebook, verify the source dataset is attached, Accelerator is **GPU T4 x2**, and Internet is **On**. Leave `RESUME_FROM=''` for the initial run. Use **Save Version → Save & Run All** once. The saved run is independent of the open browser or laptop once Kaggle has accepted it.

Output paths, per-mode checkpoints, the final archive, PASS criteria and restore procedure are the same as in `KAGGLE_GUIDE.md`. A later resume needs both the source-bundle input and a saved prior output containing `math4995/run/manifest.json`. Attach the prior output, keep the same runtime versions, and run cells 1–7. Completed valid modes are skipped. Do not edit a manifest to bypass a mismatch.

The first import's missing-secret failure produced no inference artifacts. It is not a partial model run to resume. A submitted or successful Kaggle job is also not sufficient evidence of a scientific PASS: retrieve and audit all twenty actual mode records and compact readout context first.
