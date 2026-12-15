# Kaggle preparation validation

Date: 22 October 2026. **Preparation only; no Kaggle job or pretrained inference launched.**

## Inspected before changes

The Phase 1 and Phase 1.5 reports, pinned config, dual-mode runner, contracts, prompt plans, analysis script, prepared Colab notebook, later reproducibility audit and both October 14 research reports were read. The private origin was fetched and its branches inspected. The newest detailed research plan found is the October 14 expanded report; the current October 22 request confirms G/D/E and changes the execution platform only. See `../RESEARCH_DIRECTION_STATUS.md` for dates, original paths, authority and differences.

## Changes

- Separate uploadable Kaggle notebook and setup guide; immutable Git source pin and Kaggle Secrets.
- Isolated pinned package overlay using Kaggle's existing CUDA PyTorch; only device 0 exposed.
- Thin subprocess wrapper around the unchanged tested runner; storage checkpoints and explicit execution status.
- Restore a saved notebook output/private dataset from read-only `/kaggle/input` into writable working storage.
- Archive refresh after each completed mode and on ordinary errors. No claim that unsaved files survive hard VM loss.
- CPU-only copying of original final norm parameters, epsilon, Yes/No head rows and requested FP16 casts from the pinned downloaded cache. No R1/R2/R3 readouts or normalization statistics.
- Preserved exact October 14 plan, source snapshots, installed Phi implementation and runtime package versions.

## Offline checks

Run using the existing local Python environment with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and a random tiny CPU model. No network model/data downloads, pretrained weights or CUDA inference are used by these checks.

```bash
.venv/bin/python capstone/kaggle/validate_offline.py --out outputs/kaggle-validation-release
```

Machine-readable results: `../checks/kaggle_offline_validation.json`.

The suite checks twenty tiny mode runs / ten paired questions, one model allocation, exact score parity with the prior Phase 1.5 tiny fixture, complete-run skipping, restore of nineteen completed modes plus one missing mode, identical resumed/uninterrupted comparison tables, ambiguity rejection, failure checkpoint creation, archive boundaries, and rejection of changed manifests. Original probability/weight/layer/dimension/ID/identity/IC contracts run inside the original runner and analysis throughout.

Synthetic sharded safetensors verify exact original head-row and norm extraction, FP16 casts, epsilon preservation, reusing compact context after the model cache disappears, and rejection of a different model revision. These are generated random test tensors, not model experiments.

Notebook code cells compile; only numbered cell 5 calls the GPU wrapper. Python source parses. One-GPU visibility is checked statically; actual CUDA/T4 checks execute only when the user runs notebook cell 2. The original authors' Python files, Phase 1.5 inference/analysis/config and Colab notebook are compared byte-for-byte to their checkpoints. They remain unchanged. The preserved research plan matches the parent workspace original by SHA-256.

Result: **CPU_PREPARATION_PASS**. A random tiny CPU fixture cannot establish a pretrained GPU PASS. No AUROC evaluation, full-dataset inference, G experiment or threshold calibration is run by this preparation.

## Remaining manual checks

Not executed here: Kaggle account/email/phone verification; your account's available T4 quota; private token authorization in Kaggle Secrets; actual Kaggle container dependency installation; pretrained model download/loading; CUDA FP16 execution; measured device memory; Kaggle Save Version/Quick Save/attached-output UI; actual saved-version downloads. The guide cites primary Kaggle documentation/staff guidance and distinguishes documented UI entry points from live account verification.

The first actual run must complete all ten pairs and both original mode contracts, export the compact readout context, complete the CPU analysis, and reach **GPU_SMOKE_PASS** in both analysis and execution status. If any requirement fails, retain the checkpoint/logs and investigate before proceeding. Historical paper-probability equality and equal scores across modes are not required.

## Project status

- Saved-score milestone: the October 13 independent audit reports substantial CPU AUROC replay evidence; that is separate from direct-model reproduction.
- Direct-model milestone: CPU plumbing and Kaggle orchestration checked, pretrained GPU smoke pending.
- Research: G primary (controlled R0/R1/R2/R3 with held-out R2–R0), D conservative fallback, E secondary. Latest detailed plan found remains October 14.
- Next execution: user launches **only** the ten-question GSM8K dual-mode Kaggle smoke. Later Phi–TriviaQA reproduction and G remain separate and unstarted.
