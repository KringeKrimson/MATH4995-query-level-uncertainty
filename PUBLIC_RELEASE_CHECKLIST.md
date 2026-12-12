# Public release checklist

**BLOCKED · reviewed 12 December 2026 (Hong Kong).** Keep the current GitHub repository private. A visibility change requires separate explicit approval after the listed audit gates.

## Complete or checked

- [x] Separate the upstream method, saved-score replay, independent held-out inference and post-hoc capstone analyses. [Scientific audit](docs/REPOSITORY_AUDIT.md)
- [x] Preserve upstream code, attribution, experimental locks and the original evidence. [Provenance](docs/PROVENANCE.md)
- [x] Provide a CPU quick start, input and environment guidance, and an aggregate-only report build. [Reproduction](docs/REPRODUCIBILITY.md) · [Report](report/README.md)
- [x] Screen the starting checkout and all locally reachable refs with Gitleaks, then check artifact and notebook inventories. The 24 generic candidates in each scan were classified as revision/digest values or a phrase in instructions. No credentials, student ID or private key were confirmed in the screened tree/history. Notebook versions had zero saved code output. No COMP4901B material was found in those refs.
- [x] Keep private raw outputs, model caches, presentation exports and student identification outside the release branch. Its largest starting-history blob is about 1.77 MB of upstream RAG data. No model weights or restricted archives were found in the tracked tree.

The December [repository cleanup](docs/REPOSITORY_CLEANUP.md) includes the incremental scan of the Portfolio B archive and freeze documentation. The results preserve the existing release gates.

## Blocking checks

- [ ] Resolve redistribution permissions for `capstone/triviaqa*/data/`, `capstone/phase21/evidence/cases.json`, related audit excerpts and the data bundled under `eval_ql_uncertainty/`. The upstream MIT software notice does not establish rights to third-party source content. Confirm terms for original capstone material and preserve applicable upstream notices.
- [ ] Review local home paths, account-linked Kaggle provenance and the execution screenshot at `capstone/phase4d/evidence/kaggle-complete.png` in tracked source/history. Review public exposure of commit identities and the contact-like text in the upstream RAG artifact. Keep private settings, sensitive run URLs and correspondence out of a public release. [Provenance](docs/PROVENANCE.md)
- [ ] Agree on a release route. A reviewed clean snapshot in a separate public repository can preserve the current private history and credit the upstream commit. Making the existing repository public requires clearing its complete history. Any history rewrite or force-push needs separate explicit authorization.
- [ ] Before making any repository public, verify the exact remote target, intended default branch, accessible refs, forks, releases, Actions history/logs and attachments using owner access. Rescan the candidate and verify links and reproduction from a clean checkout. The local scan did not cover GitHub-only assets or refs.
- [ ] Obtain explicit approval for the selected publication and repository after those checks.

## Visibility change for the existing repository

Use either route only after the existing repository passes the release gate.

**GitHub:** Open the repository → **Settings** → **General** → **Danger Zone** → **Change repository visibility** → **Change visibility** → choose **Public**. Verify the repository, acknowledge the effects and click **Make this repository public**. [GitHub visibility documentation](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility)

**GitHub CLI** with an authenticated account that has admin rights:

```sh
gh repo view KringeKrimson/MATH4995-query-level-uncertainty --json nameWithOwner,visibility,defaultBranchRef
gh repo edit KringeKrimson/MATH4995-query-level-uncertainty --visibility public --accept-visibility-change-consequences
gh repo view KringeKrimson/MATH4995-query-level-uncertainty --json nameWithOwner,visibility
```

[GitHub CLI flag reference](https://cli.github.com/manual/gh_repo_edit)
