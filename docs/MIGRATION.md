# Physical repository migration

The migration branch is `codex/physical-restructure`. The source is commit `3f51234` at `snapshot/pre-physical-restructure-2026-12-15`. The older recovery tag `snapshot/research-2026-12-13` remains at `241e2f4`. [Browse the original tree on GitHub](https://github.com/KringeKrimson/MATH4995-query-level-uncertainty/tree/3f51234867c1146168254b2e466f1bdc9594e795)

## Physical layout and classification

| Before | After | Classification |
|---|---|---|
| `capstone/replay_reference.py`, `capstone/data/` | `src/ic_research/reproduction.py`, `tests/fixtures/reproduction/` | Checkout-only reproduction, frozen small inputs and verification |
| `capstone/extension_g/readouts.py` and the Qwen adapter | `src/ic_research/normalization/` | Reusable CPU scientific readouts |
| `capstone/portfolio_b/*.py` | `src/ic_research/retrospective/` | Shared runner for released-score validation, factorial ablation, pair ranking, localization, exact label sensitivity and threshold stability |
| Phi and Qwen prospective protocols and locks | `experiments/normalization/{phi,qwen}/` | Final methods, model reports, manifests and locks |
| Portfolio B and original policy specifications | `experiments/retrospective/`, `experiments/threshold-stability/` | Scientific experiment specifications |
| Main phase evidence and result images | `results/{reproduction,normalization,retrospective,threshold-stability}/` | Canonical tables, diagnostic plots and validation receipts |
| 11 inference notebooks | `notebooks/{reproduction,pilots,normalization}/` | Launch recipes and immutable notebook records |
| Root upstream code, upstream license and original README | `upstream/` | Original project subtree, with its setup metadata and assets |
| Pilot code, superseded scripts, phase records and older plans | `archive/` | Historical records, grouped by study and model |
| Report source and publication previews | `report/` and `figures/` | Compiled paper, LaTeX, bibliography and previews |
| Local build caches and captures | Ignored paths, including `outputs/` and `report/build/` | Regenerable build products and separately protected inputs |

The [per-file migration map](../archive/PATHS.tsv) lists all 458 physical moves. The former `capstone/` paths are absent from the tracked tree. Current documentation uses the renamed locations. The prior navigation audit, report plan and chronology moved into [the archive](../archive/README.md). Historical plot formats and duplicate information in dated receipts remain part of the evidence record. The report now reads canonical tables in `results/`.

## Compatibility

- **Active code.** The top-level Python package uses a standard `src/` layout. The matrix replay and Qwen adapter changed only path resolution. The Phi readout, seven retrospective modules and upstream implementation are byte-identical.
- **Historical filenames.** The [recovery command](../archive/README.md#historical-material-and-exact-path-recovery) restores the former tree, including original imports, protocol-relative paths, evidence filenames and notebook pins. To replay Portfolio B against protected data, it restores the original `4e3a2e5` execution base and makes the required local inputs available in a separate scratch workspace. The migrated runner uses that recovered input layout.
- **Locked text.** The frozen protocols, model reports, execution receipts and original upstream README preserve their original references. Read these in the recovered layout when following historical relative links. The Portfolio B specification has workspace-root links. At its original workspace location, the paths starting `query_level_uncertainty/` resolve to the restored checkout. Three references across that specification and the October planning record point to outer workspace documents, including the detailed reproducibility audit and research extension evaluation. Those files remain local and can be found by their original names in the authorized source workspace. The recovery tool handles the tracked repository portion.
- **Notebooks.** Their original imports and execution paths resolve in the source checkout or pinned bundle recorded in each notebook. Copying a notebook from its new directory into a newly laid-out inference checkout can bypass that assumption. Use the [notebook guide](../notebooks/README.md) and archived bundles. This migration did not initiate inference.

## Verification

- All 489 pre-migration files are accounted for. Of 458 physical moves, 453 are byte-identical. The other five are the two path-adjusted Python modules and three relocated documents with updated links. Frozen manifests, numerical results, notebooks and historical receipts preserve their original bytes.
- The full Portfolio B CPU replay reproduced 24 frozen tables and figures byte for byte and matched six analytical receipts after excluding timing and cache-container metadata. It reproduced the original 8,470-file source ledger digest. A separate pass verified the 8,042 protected capture and audit paths in the original workspace. The seven original analysis modules retain their receipt hashes.
- All 11 notebook files are byte-identical. The 75 Python cells parsed and 24 literal source paths resolved in the recovered tree. The Phi development and sealed-stage CPU fixtures passed their original clone, archive and restore checks. Their scratch inputs contained only the exact expected files. No GPU cells were run.
- The relocated report builds to 16 pages. Its reproducibility appendix points to the new data paths and the four publication figures retain identical PDF bytes. The ten-matrix reproduction output matches the existing receipt. Synthetic factorial, ranking, localization, label and threshold checks passed, together with the relocated normalization adapters.
- Markdown repository references were checked in both layouts. The current entry points resolve directly and byte-locked documents can be read in the recovered checkout. The three outer-workspace references were verified against original local files. External citations and private execution URLs retain their original destinations.

The [reproduction guide](REPRODUCIBILITY.md) gives the commands. The protected handoff in `outputs/` and external audit data remain outside the staged tree.
