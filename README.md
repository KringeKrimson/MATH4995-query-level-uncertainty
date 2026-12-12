# Dissecting Internal Confidence in Large Language Models

Sushobhan Rai · MATH4995 Individual Capstone Project · HKUST · Fall 2026

How much of Internal Confidence's discriminative performance comes from aggregating intermediate layers? How sensitive are its rankings and acceptance decisions to the intermediate readout? This capstone addresses the questions with a release audit, two prospective comparisons, and retrospective analysis of the frozen results.

## Method and evidence

Lihu Chen, Gerard de Melo, Fabian M. Suchanek and Gaël Varoquaux introduced **Internal Confidence (IC)** at ICLR 2026. The method asks a model to assess whether it can answer a question before generating the answer. It projects selected layer–token states onto the YES and NO output logits and averages the resulting two-way probabilities, with more weight near the final layer and token. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/3a07c3a67cfe50d3236b71fb674c7f30-Paper-Conference.pdf) · [Upstream source](https://github.com/tigerchen52/query_level_uncertainty)

The capstone checked the released score arrays and documented mismatches in suffix handling, the Phi–SciQ cohort, and reported calibration metrics. It then ran fresh, controlled TriviaQA experiments. **R0** applies the pretrained output head directly. **R2** first applies the model's pretrained final RMSNorm to each selected nonfinal state. Both readouts share the already normalized final row, output head, aggregation, generated answers and labels. [Repository audit](docs/REPOSITORY_AUDIT.md)

| Held-out study | Questions | R0 weighted AUROC | R2 weighted AUROC | R2 − R0, paired 95% CI |
|---|---:|---:|---:|---:|
| Phi-3-mini-4k-instruct | 2,000 | 0.63753 | 0.63928 | +0.00174 [−0.00564, +0.00901] |
| Qwen2.5-3B-Instruct | 2,000 | 0.66126 | 0.66315 | +0.00189 [+0.00083, +0.00297] |

Both intervals lie inside the prespecified ±0.01 practical margin. The Phi interval crosses zero, and the Qwen interval excludes zero. The shared final row carries about 72.1% of the layer weight. Weighted score differences are therefore about 27.9% of the intermediate-only differences. The AUROC result is empirical because weighting can still change the order of questions. [Held-out aggregates](capstone/phase4d/evidence/study_comparison.csv) · [Phi report](capstone/phase33/REPORT.md) · [Qwen report](capstone/phase4d/REPORT.md)

The **retrospective Portfolio B analysis** matched the token window while isolating the incremental effect of aggregating more layers. Among eight regularly sized released configurations, the change in AUROC ranged from −0.01440 to +0.03629. Pair-credit analysis on the new Phi and Qwen cohorts found different degrees of ranking movement despite similar net AUROC changes. [Results and figures](capstone/portfolio_b/evidence/) · [Scientific scope and limits](docs/FINAL_RESEARCH_FREEZE.md)

The **exploratory** policy analysis used thresholds that targeted 25% coverage on development scores. Reusing the R0 threshold with R2 changed evaluation coverage from 23.85% to 37.80% for Phi and 20.65% to 52.70% for Qwen. Model- and readout-specific thresholds brought coverage back to 24.45% and 20.55%, respectively. Similar AUROC did not preserve those numerical operating points. [Threshold data](capstone/phase5/evidence/threshold_transfer.csv) · [Policy analysis](capstone/phase5/EXPLORATORY_FINDINGS.md)

## CPU quick start

From the repository root, with Python 3.11 and a clean virtual environment:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.6.0' -r capstone/requirements-smoke.txt
python capstone/replay_reference.py --n 10 --out outputs/reference_replay.json
```

Expect **10 saved matrices** to pass independent aggregation and query-alignment checks. This replay requires no model download, GPU or credentials. The [reproduction guide](docs/REPRODUCIBILITY.md) lists dependencies, notebook entry points, environment pins, protected inputs and figure build commands.

## Repository map

| Path | Contents |
|---|---|
| [`ql_uncertainty/`](ql_uncertainty/), [`eval_ql_uncertainty/`](eval_ql_uncertainty/) | Upstream implementation, evaluation and bundled artifacts |
| [`docs/upstream/`](docs/upstream/) | Original README and its figures |
| [`capstone/`](capstone/README.md) | Chronological index to experiment source, protocols, aggregate evidence and validation receipts |
| [`docs/`](docs/) | [Research freeze](docs/FINAL_RESEARCH_FREEZE.md), [claim evidence](docs/CLAIM_EVIDENCE_MATRIX.md), [reproduction guide](docs/REPRODUCIBILITY.md) and [repository audit](docs/REPOSITORY_CLEANUP.md) |
| [`report/`](report/README.md) | Editable NeurIPS-style final report, bibliography and PDF build instructions |

The held-out studies use disjoint reservations from the official TriviaQA train source and a fixed canonical-reference ROUGE-L F1 target greater than 0.3. This is one lexical evaluator and can miss valid answers. The experiments share conditions **within** each model. The Phi and Qwen cohorts, tokenization and extraction windows differ. Neither the score replay nor the new experiments recover all original paper procedures. One Kaggle T4 was used per new held-out run. Protected per-query captures and model weights are outside Git. [Provenance and permissions](docs/PROVENANCE.md)

Cite the paper for the original method and [the capstone citation record](CITATION.cff) for this study. The [MIT notice](LICENSE) accompanies the upstream code. See [provenance](docs/PROVENANCE.md) for the separate status of capstone additions and third-party assets. The [release checklist](PUBLIC_RELEASE_CHECKLIST.md) records the visibility gate.
