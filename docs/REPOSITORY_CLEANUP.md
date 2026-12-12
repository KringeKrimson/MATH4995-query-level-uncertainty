# Repository cleanup and submission readiness

Audit date 12 December 2026, Hong Kong. Starting checkout `cec8736` contained 474 tracked paths and approximately 73 MiB of file contents. Local Git storage was about 19 MiB.

## Navigation and retention

| Area | Role and change |
|---|---|
| [Upstream implementation](../ql_uncertainty/) and [evaluation](../eval_ql_uncertainty/) | Preserved code and bundled inputs. The original [upstream README](upstream/README.md) was already archived. |
| [Capstone phases](../capstone/README.md) | Chronological index now includes Portfolio B. Phase-specific protocols, recovery notebooks, receipts, interim decisions and superseded plans remain at their recorded paths. Start with the index and final freeze. |
| [Experimental archive](FINAL_RESEARCH_FREEZE.md) | The immutable Portfolio B implementation and aggregates are in `7cb1b20`. The approved [claim map](CLAIM_EVIDENCE_MATRIX.md) is the consolidated route from claims to artifacts. |
| [Reproduction guide](REPRODUCIBILITY.md) | Distinguishes checks available from a Git checkout from protected replay and new inference. Points to actual recovery notebook and sealed templates with run provenance. |
| [Report](../report/README.md) | Separate editable LaTeX source, aggregate-only build and local-only private author fields. |
| Ignored local files | Raw captures, model and dependency caches, generated PDFs, temporary analyses and presentations stay outside Git. |

The cleanup consolidates entry points and archive guidance. It lists earlier plans as historical by phase, keeping their original text and dates. No files were moved or removed. Existing paths are used by locked notebooks, release audits, reports and the original source ledger. The original Portfolio B ledger verified 8,470 files before editing. The archival record keeps launch-time versions of the administrative files edited in the cleanup or subsequent report revision.

## Tracking and privacy

- The prior [release audit](../PUBLIC_RELEASE_CHECKLIST.md) scanned locally reachable history through the earlier audit. The incremental Gitleaks scan of `a8245ad..cec8736` found zero candidates. The protected output tree, private author file, build directory, local environment and model cache remain ignored.
- No tracked model weights, private report identity file or raw capstone held-out captures were found. Existing shared public-source fixtures and debugging audit excerpts remain subject to redistribution review. The only tracked PEM files are workflow public keys.
- The path review found 24 tracked Markdown, Python, JSON or notebook files with at least one local home path, Kaggle mount path or account-linked Kaggle URL. Portable archival entry points live in the reproduction guide. Private execution receipts and historical locks remain intact. The planned report build needs no Kaggle location.
- The largest tracked file is a 1.77 MB upstream RAG artifact. Release still requires a separate redistribution and privacy review, including historical contact-like text, account details and third-party data. The private repository and Git history are retained. [Release gate](../PUBLIC_RELEASE_CHECKLIST.md)

## Local storage opportunities

Measurements are approximate and relate to the audit checkout. The largest ignored directories contain protected evidence as well as recoverable files.

| Area | Approximate size | Retention implication |
|---|---:|---|
| `outputs/` | 13.75 GiB | Qwen and Phi held-out runs account for roughly 6.90 and 3.33 GiB respectively. Keep the primary protected captures, encrypted archives and independent validation records. |
| Two Portfolio B runs | 108 MiB each | 48 same-path files match byte for byte, representing up to 108 MiB in one copy. About 106 MiB is protected. Review custody and the second-run evidence before any consolidation. |
| `.venv/` and `.hf-cache/` | 890 MiB and 2.3 MiB | Reconstructable given distributions, pinned revisions and suitable access. A cache may be needed for offline checks. |
| Local presentation and report build | 537 MiB and under 1 MiB | Report build products are regenerable. Presentation assets and historical exports require separate review. |

Sizes on overlapping rows are not additive. Nothing was deleted, deduplicated or moved. To reclaim space, first agree which archived copies and caches may be recreated and verify the corresponding checksums and access.

## Checks

From a disposable checkout, the saved-array replay passed on ten stored matrices including independent aggregation and query alignment. Portfolio B's synthetic checks passed, including all nine pair transitions, ties and class/cluster resampling fixtures. The 75 Python code cells across 11 tracked notebooks parsed after stripping notebook shell directives. This checks syntax and the local CPU entry points. The existing dated receipts remain the verification of protected replay and GPU execution.
