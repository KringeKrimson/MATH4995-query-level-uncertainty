# Historical material and exact-path recovery

The [development chronology](DEVELOPMENT_CHRONOLOGY.md), [pilots](pilots/) and [planning records](plans/) preserve the development decisions. The original smoke workflows and preliminary inference code are under [Reproduction](reproduction/). Model-specific reference, development and sealed-stage implementations are grouped under [Normalization](normalization/). The [initial threshold study](threshold-stability/) retains its original scripts and audit trail.

**Snapshot before the move.** Tag `snapshot/pre-physical-restructure-2026-12-15` points to `3f51234`. This snapshot includes every originally tracked project file under its old path. The earlier recovery tag `snapshot/research-2026-12-13` remains at `241e2f4`. The [path map](PATHS.tsv) gives the current location of every physically moved file.

[Browse the original layout on GitHub](https://github.com/KringeKrimson/MATH4995-query-level-uncertainty/tree/3f51234867c1146168254b2e466f1bdc9594e795). The historical source, notebook content, manifests, receipts and locked Markdown retain byte-identical internal path references. This includes the methodology and held-out reports linked from the [model experiments](../experiments/normalization/README.md). Open the original files and follow their relative links in a disposable recovery checkout. This also preserves original path-based source gates and imports.

```sh
python archive/restore_workspace.py /path/to/new/historical-workspace
cd /path/to/new/historical-workspace/query_level_uncertainty
git rev-parse --short HEAD
```

The expected revision is `3f51234`. The recovery tool creates a local clone, with zero inference or network traffic. For a notebook with an earlier revision lock, use that commit inside the disposable checkout and the original source bundle named by its notebook and provenance receipt. The source layout is recoverable from Git history even when an old reference names a private capture or notebook version that requires separate access. Some planning links start at the outer MATH4995 workspace. These are recorded in [the migration notes](../docs/MIGRATION.md).

For protected Portfolio B inputs, follow the [authorized replay](../docs/REPRODUCIBILITY.md#replay-portfolio-b-with-authorized-inputs). Keep scratch workspaces and captures out of staging. The root [release checklist](../PUBLIC_RELEASE_CHECKLIST.md) applies to archived as well as current files.
