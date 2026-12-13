# Research repository architecture

Prepared 13 December 2026 for examination and repository review. The validated base is commit `241e2f4`, recoverable through the annotated local tag `snapshot/research-2026-12-13`. The project-first work is on `codex/research-repository`. The previous branch remains at the validated base. The tag preserves the tracked tree. The protected input and output store remains under its existing local custody and is covered by the frozen integrity ledger.

## Before and after

Tree excerpts show the paths a new reader uses first.

```text
Before
├── README.md
├── capstone/
│   ├── phase3…phase4d/       # protocol, inference, analysis and receipts
│   ├── phase5/               # exploratory policy and calibration
│   └── portfolio_b/          # retrospective analyses and evidence
├── docs/                     # audit, freeze and historical records
├── report/                   # LaTeX source and build
├── ql_uncertainty/           # upstream inference
└── eval_ql_uncertainty/      # upstream evaluation and bundled inputs
```

```text
After
├── README.md                 # scientific question, findings and quick start
├── report/
│   ├── MATH4995-final-report.pdf
│   └── README.md             # source, aggregate-only build and private copy
├── experiments/README.md     # seven contribution-based reproduction routes
├── results/README.md         # canonical aggregate tables and receipts
├── figures/                  # four publication-figure previews and source links
├── docs/
│   ├── README.md             # scope, provenance, method and verification index
│   └── upstream/             # original authors' README and companion figures
├── capstone/                 # stable implementations, tests and provenance archive
├── ql_uncertainty/          # upstream inference
└── eval_ql_uncertainty/     # upstream evaluation and bundled inputs
```

The new indexes link to canonical records. Pipelines, validation fixtures, manifests and archived checksums keep their existing paths. The original `run.py`, `pyproject.toml` and both upstream packages stay at the root. The [chronological index](../capstone/README.md) serves as the development archive. Separate `src/`, `tests/`, `upstream/` and `archive/` directories would require moving isolated pieces of the frozen workflow. The report PDF is an ID-free reading copy. The four previews are rendered from the publication PDFs and contain aggregate data only. The vector plots can be rebuilt with the [existing report renderer](../report/publication_figures.py).

## Recommended repository arrangement

Use the project-first branch in the existing private repository for examination. This preserves the source and analytic history, existing experiment paths and upstream ancestry at `5c15b32a6f9f36688098d0a749cb68bad11e9f23`. A separate public repository is the preferred future portfolio route once an allow-listed export passes the rights and privacy review. It can carry the approved report, code, figures and aggregates, with upstream license notices and source pins. Reproduction instructions for that export should point to upstream providers for excluded inputs and explain which checks require private archives.

- **Proposed GitHub name** `dissecting-internal-confidence`
- **Proposed GitHub description** “HKUST MATH4995 capstone on Internal Confidence in language models, covering layer/token aggregation, intermediate readout normalization, ranking and threshold stability.”
- **Citation** [CITATION.cff](../CITATION.cff) names the capstone report as the preferred citation and credits Chen et al. for IC. The code URL stays attached to the existing repository until a new destination is approved.

## Release audit

- Reachable local history was scanned with Gitleaks 8.30.1. The 24 generic pattern candidates match the revision or digest strings and one prose match identified in the [prior audit](REPOSITORY_CLEANUP.md). A separate targeted check found no labeled student-ID or private-key candidates in the tracked tree or historical text. The only tracked PEM files are public workflow keys. All 11 tracked notebooks have empty saved outputs.
- The current archive contains known disclosure material, including machine-specific paths, account-linked Kaggle provenance, Git author identities, an execution screenshot, upstream contact-like text and some raw debugging examples. Scanning 67 existing commits found 26 tracked files containing local home, temporary workspace or file paths and 16 containing Kaggle notebook links at the validated base. These may overlap. The new entry points keep relative paths and link to provenance while retaining records in the private archive.
- Model weights, held-out question-level outputs, private keys, local secrets and the private report title block stay outside Git. The aggregate figures and report use no model downloads or protected inputs. Per-row metadata, early debugging fixtures and bundled upstream JSON need review before any public export.
- The [asset-level permissions table](PROVENANCE.md) distinguishes the upstream MIT notice, the GSM8K notice, Phi and Qwen terms, and the unresolved redistribution status of TriviaQA and the authors' score data. The [release checklist](../PUBLIC_RELEASE_CHECKLIST.md) records the remaining gates. A history-preserving move of this repository to public visibility would expose existing history and is a poor fit for the proposed portfolio.

## Verification

- A fresh, aggregate-only export compiled the 16-page NeurIPS report. The included PDF matched the rebuilt report text, and the renderer reproduced all four publication PDFs byte for byte. The four committed PNG previews matched the rebuilt figure pixels.
- The CPU quick start passed on ten stored matrices. Synthetic factorial, pair, tie, label-extrema and threshold checks passed, along with 171 numerical and checksum checks against frozen results. The historical GPU workflows are linked to their original execution receipts.
- All 203 relative links and image references in the 11 project-facing Markdown files resolved. A full history-document link inventory found the same seven workspace-dependent references as the baseline. They are in the frozen Portfolio B specification and October planning record.
- GitHub-flavored Markdown rendered locally to two correctly formed README tables, two image elements with alternative text and working relative asset paths. The actual hosted README will be checked when a remote branch is approved. The citation file validates against the official CFF 1.2.0 schema.

## Decisions for the owner

- Approve the project-first structure for private examination. Confirm the preferred name and repository description before any remote change.
- Choose terms for the original code, report and figures. For a public snapshot, approve the exact export after resolving any third-party material it includes. The [release checklist](../PUBLIC_RELEASE_CHECKLIST.md) documents the permissions and privacy checks.
