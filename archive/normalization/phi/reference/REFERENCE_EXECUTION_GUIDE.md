# Reference-only Kaggle execution and recovery — v1

**Prepared only. Do not press Run All or Save & Run All until the next explicit approval for the 500 unlabeled reference queries.** Development/test inference and test unsealing remain forbidden. No rerun of prior debugging jobs is needed.

## Prepared inputs and notebook

- Notebook: `capstone/phase3/MATH4995_kaggle_reference500_v1.ipynb`.
- Local private-input folder: `outputs/phase3-reference-input/`.
- That folder contains the pinned Git source bundle, **only** the 500 label-free reference questions, and a checksum receipt. It contains no raw development/test rows, gold answers/aliases for reserved research queries, research outputs or credentials. The Git bundle contains private project code/history and cohort membership metadata; it must remain private. It has not been uploaded in Phase 3.
- Source/data/notebook pins and validation are recorded in [notebook preparation evidence](evidence/notebook_preparation.json). The notebook verifies bundle, checkout, question export and cohort hashes before execution. It needs no GitHub token or Kaggle Secret. Hugging Face's pinned public Phi checkpoint has the same access assumptions as the successful debug32 job; any actual account/license prompt remains a user action.

After execution approval, the agent can perform the ordinary upload and setup. If doing it manually:

1. Sign into the already verified Kaggle account. Create a **private** Dataset from `outputs/phase3-reference-input/`; check visibility before uploading. Do not upload `outputs/research-cohort-v1/sealed/` or a parent folder.
2. Create a separate **private** Kaggle notebook. Use its editor's **File → Import Notebook**, choose the prepared `.ipynb`, and import. Add the new private source/reference dataset through **Add Input**.
3. Choose **Settings → Accelerator → GPU T4 x2** and turn **Internet on**. The notebook exposes `CUDA_VISIBLE_DEVICES=0`, verifies one visible T4 and loads one FP16 model. Do not pool the devices or change dtype, prompts, source pins or positions.
4. Keep `RESUME_FROM=''` for the first job. Do not run interactive cells. Once authorized, use **Save Version → Save & Run All (Commit)**, confirm the GPU setting in Advanced Settings, and save **one** version. Give it a name identifying G-reference-v1 and the source pin. This starts a fresh unattended job; closing the browser does not stop the saved batch job.
5. Wait for **Successful**, inspect Logs for 20 committed reference chunks and inspect Output. Download `math4995-g-reference-v1.zip` and `reference-independent-audit.json`. Do not treat the local CPU preparation receipt as a GPU success receipt.

The cells perform: (1) input/source checks, (2) the isolated validated Python/Torch stack and T4 preflight, (3) optional compatible checkpoint restore, (4) tokenizer-only verification of all 500 questions, (5) assessment-only extraction, (6) separate CPU artifact audit, (7) a single final archive. **There is no greedy answer generation, correctness evaluator call, development/test reader, AUROC analysis or label-dependent fitting.**

## Checkpoints and preservation

Each query is committed by an atomic directory rename containing a tensor file and hash-bound JSON. Committed queries are validated and skipped on resume. They are never silently overwritten. Twenty chunks of **25 queries** produce immutable individual archives; the whole run is archived only once at the end. A crash after a chunk zip rename but before its sidecar write can be repaired by checking it against committed records, entirely on CPU. Corruption or identity mismatches stop rather than regenerating data.

Kaggle's saved version preserves `/kaggle/working` as its output when the job completes and output capture succeeds. The run and all archives are written there; model cache and isolated dependencies use `/tmp` and are not part of the saved output. Checkpoints are recoverable from a captured saved-version output, not from an assumed persistent VM. **A hard VM loss before output capture can still lose unsaved working data.** Per-query atomic files and chunk archives do not themselves provide external cloud replication. This limitation is explicit; no unapproved external storage is configured.

For a captured interrupted run, first preserve/download its outputs and logs. After agent review and any needed execution authorization, attach that prior **reference-v1** output and the same private input to a new saved version. Cell 3 finds one matching `G_REFERENCE_ONLY_500` manifest or uses an explicit `RESUME_FROM` root. It copies into an empty writable output; no merging. The runner verifies exact source/config/cohort/runtime identity, revalidates existing records and resumes only missing queries. A complete checkpoint exits without allocating a model. Do not edit a manifest to bypass a mismatch.

An uncommitted `staging/` query requires CPU review before any resumed inference; it is not assumed scientifically valid and is not silently deleted/repeated. A missing/corrupt completed record or archive also requires review. Save & Run All is not an automatic retry policy and preparation grants no GPU retry authorization.

## Artifact review after the authorized run

Expected output: 500 immutable query records with assessment prompts/IDs/positions, selected FP16 states/logits/PYES/original IC and weights, common CPU-float32 raw logits/margins, per-query hashes/timing/memory; pinned source/library/runtime/context provenance; 20 chunk archives/sidecars; progress and completion status; `frozen_temperatures_v1.json` with scales/temperatures and all source-record hashes; compact validation reports. No generated answer or correctness label should be present.

The independent audit checks source/cohort/context identities, all 500 token plans, original IC/weights/probability reconstruction, stored state/logit precision and dimensions, raw float32 projection against independent float64 mathematics, every chunk checksum, positive reference-only scale reduction and final T=1. It verifies saved temperatures rather than overwriting them. The standalone audit writes its report outside raw outputs and checks raw bytes remain unchanged. Use the pinned source commit and reference input; do not use a later edited implementation against an old run.

`reference.py audit --data <reference-questions.jsonl> --out <downloaded raw run root> --audit-report <separate report.json>` is CPU-only. The notebook performs this once in the isolated environment; after downloading, the agent can independently repeat it on CPU. The actual production temperature file and validation result must be reviewed and hash-locked before any future development/test experiment.

Expected resources are estimates: one 16 GiB T4, roughly 8–10 GiB usable VRAM and 10–25 minutes wall time allowing installation/download/I/O. Record actual values from the first approved run. **Current verdict: preparation GO, execution awaiting separate approval. No manual Kaggle action is required now.**
