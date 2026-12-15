# Release checklist

**Status: private examination branch.** A separate public snapshot is the proposed release route. [Repository migration and recovery](docs/MIGRATION.md)

## Local preparation

- [x] Preserve the upstream source commit, original README, evaluation files and [MIT notice](upstream/LICENSE).
- [x] Index the report, aggregate results, verification receipts and replay scripts by research contribution.
- [x] Build the ID-free report from tracked aggregates and keep the private title block, protected outputs, model files and credentials outside Git.
- [x] Check reachable history and tracked files for secrets and disclosure risks. The [architecture audit](archive/plans/REPOSITORY_ARCHITECTURE.md#release-audit) and [prior inventory](archive/plans/REPOSITORY_CLEANUP.md) record the scope and findings.

## Gates for a future public snapshot

- [ ] Approve the publication of original capstone materials, including the report, figures, results and any code presented for reuse. Choose terms for each category. The upstream MIT notice applies to upstream material. Keep distinct notices when they apply.
- [ ] Confirm redistribution rights for any included third-party data or example. The pinned TriviaQA card says the University of Washington does not own the rights to the questions and documents. The reviewed metadata for the authors' score release did not establish a redistribution grant. Prefer provider links and pinned hashes for these sources. Include the OpenAI MIT notice if GSM8K copies are cleared for inclusion. [Asset-level provenance](docs/PROVENANCE.md)
- [ ] Review and exclude unapproved pilot excerpts, historical logs and notebook receipts, account-linked identifiers, local paths and upstream RAG content. Screen cohort manifests and individual validation receipts for per-record identifiers before allowing them into the export. Keep the existing private history as the examination archive.
- [ ] Verify owner, repository name, artifact list and permissions. Review all candidate refs, release assets, attachments and metadata. Re-run the privacy scan and checkout-only verification on the exact allow-listed export, with reproduction instructions aligned to its available inputs.
- [ ] Obtain explicit approval of the repository, exact export and publication action before transferring it. Verify the remote Markdown rendering and upload only approved assets at that point.

A project-first branch in the current repository is suitable for the existing private examination workflow. A public snapshot can credit the preserved upstream commit and link to inputs without carrying the current archive's protected or uncleared materials.
