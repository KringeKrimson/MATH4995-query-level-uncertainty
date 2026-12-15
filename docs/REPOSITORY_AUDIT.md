# Repository audit

Audit snapshot: `df221bbac43cff5481757e82831784bbf2397962`, 23 November 2026 (Hong Kong). The private default branch was `codex/phase1-environment`. The authors' upstream was pinned at `5c15b32a6f9f36688098d0a749cb68bad11e9f23`. There were 58 commits across local refs and 412 tracked paths. The only visible untracked directory was the local presentation. Raw outputs, the model cache and the virtual environment were outside Git.

| Evidence class | What was completed | Where to inspect it |
|---|---|---|
| Upstream method | Query self-assessment, fixed YES/NO output-head readouts at layer–token cells, top-right, naive averaging, and end-centered weighted IC | [Method](../upstream/ql_uncertainty/internal_confidence.py), [released evaluation](../upstream/eval_ql_uncertainty/run_ic.py) |
| Saved-score replay | An earlier artifact audit recovered all 27 per-task AUROCs for the three IC variants and 45 conventional baseline AUROCs at published precision. A bounded replay independently checks the aggregation and score alignment | [Current bounded replay](../src/ic_research/reproduction.py), [original audit summary and citations](AUDIT_AND_LITERATURE.md) |
| Fresh inference | Dual-mode GSM8K smoke and TriviaQA debugging, then Phi 500 reference / 500 development / 2,000 held-out, and Qwen 100 development / 2,000 held-out | [Phi capture](../experiments/normalization/phi/held-out-report.md), [Qwen capture](../experiments/normalization/qwen/held-out-report.md) |
| Mechanistic analysis | Exact shared-final-row decomposition. Phi locality and ranking sweeps were exploratory after unsealing. Qwen intermediate diagnostics were predeclared and descriptive | [Phase 4A](../archive/normalization/mechanistic-followup/MECHANISTIC_FINDINGS.md), [cross-study data](../results/normalization/study_comparison.csv) |
| Decision stability | Post-hoc transfer and re-estimation of development thresholds, matched-coverage controls, AURC and calibration diagnostics using cached scores | [Phase 5](../experiments/threshold-stability/findings.md) |

## Reproduction boundaries

- The current API and the saved Phi reference arrays give different suffix conventions. The smoke test exercised both. The independent experiments use explicit, pinned prompts, token positions and generation policies. Historical in-context examples, tokenizer/scoring environment and generation code were not fully recoverable.
- The Phi–SciQ release has 1,250 IC records. Its 1,000-record suffix exclusion leaves 250 evaluated IC queries, whereas conventional baseline artifacts yield 9,000. Matching rounded AUROC therefore does not validate common-cohort comparability.
- In the released evaluator, ECE is 10-bin top-label multiclass ECE on `[1-s, s]`. The earlier replay matched 25 of 27 published variant values. Two Phi top-right entries differ. The code labeled “PRR” normalizes AUROC against a random draw and an ideal score. The draws are unseeded, and the calculation differs from a prediction–rejection curve statistic.
- The released Table 1 evaluator holds out a trailing development slice and uses the final-corner center directly. The paper's supplementary TruthfulQA setup reports choosing centers with 100 labeled queries. The query IDs, search procedure and disjoint test membership could not be independently recovered. An explicit index of zero is also treated as the default by the released aggregation's truthiness check. The extensions hold the center fixed. They did not test center generalization, center-selection bias or bootstrap stability of fitted centers. Their paired AUROC bootstrap holds the scoring rule fixed.
- The active path in the released RAG script overwrites the score with a random value. The published RAG, deep-thinking, cascade and latency claims remain upstream results. This capstone did not reproduce them or run deployment evaluations. Strict-alias and other lexical diagnostics do not establish semantic correctness.

## Maintenance decisions

The upstream README, software and figures now share the upstream tree. The home README and capstone index now describe the completed studies. Upstream source, its data paths and the MIT notice are retained. Phase directories contain code, locks, receipts, aggregate outputs and their figures side by side because relocating them would break versioned paths or obscure the capture record. The once-prepared notebooks and their actual saved execution versions have separate roles, documented under each phase. The upstream packaging metadata is historical and does not declare all capstone dependencies. Use the pinned requirements and source-tree commands in [the reproduction guide](REPRODUCIBILITY.md).

The current tree and locally reachable history were screened for publication. [The release checklist](../PUBLIC_RELEASE_CHECKLIST.md) records the findings and hold conditions.

## Release-preparation validation

| Check | Outcome |
|---|---|
| README CPU quick start | Ten bundled GSM8K/Phi arrays replayed with score and query alignment and independent aggregation within 1e-12. The preinstalled pinned environment was used. |
| Wider original-paper artifact replay | Reran the independent NumPy audit against previously cached published artifacts. The 27 variant AUROCs, 45 conventional-baseline AUROCs, cohort alignment and ECE diagnostics matched the previous replay file byte for byte. Full source arrays come from the upstream release. |
| Synthetic and cached-fixture tests | Passed the dual-mode Kaggle CPU smoke, both TriviaQA pilot validators, Phi extension/reference/development/sealed-workflow tests, notebook clone/restore fixtures, and the Qwen adapter tests with reservation skipped. Ran them in a disposable checkout with the pinned local tokenizer and required protected fixtures. Historical notebook tests require the exact original input folder contents, so later upload metadata was excluded from the fixture copies. |
| Static validation | The 11 tracked notebooks' 75 code cells compiled after removing notebook-shell and magic lines. The 78 existing Python sources parsed. Local links and image paths in the new guides and archived README resolve. |
| Policy rerun | The Phase 5 CPU analysis and independent validator passed on 4,600 cached records. All six principal CSVs and the three PNG figures reproduced byte for byte. SVG files regenerated as well. |
| Author source and evidence | Upstream implementation, evaluation, package metadata, license, figures and original README retained byte for byte. Frozen capstone protocols, notebooks, code and evidence paths preserved. |

Fresh pretrained GPU experiments, cloud notebook jobs, model-weight downloads, and new reservations were outside this validation. Exact results for inaccessible original methods are limited as documented above. GitHub-only refs, attachments and logs require owner-side review.
