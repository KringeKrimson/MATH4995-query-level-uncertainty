# Dissecting Internal Confidence in Large Language Models

**Layer Aggregation, Readout Sensitivity and Decision Stability**

Sushobhan Rai · MATH4995 Individual Capstone Project · The Hong Kong University of Science and Technology · Fall 2026

[Research report (PDF)](report/MATH4995-final-report.pdf) · [Experiments and reproduction](experiments/README.md) · [Results and validation](results/README.md) · [Figures](figures/README.md) · [Cite this work](CITATION.cff)

A language model can use a query-level confidence score to decide whether to answer, retrieve more evidence or abstain before generating a response. How much does that score gain from intermediate layers? How sensitive are its rankings and acceptance decisions to the way those layers are read?

Chen, de Melo, Suchanek and Varoquaux introduced **Internal Confidence (IC)** at ICLR 2026. Their method projects hidden states from a self-assessment prompt onto the YES and NO logits and averages the resulting probabilities, giving greater weight to states near the final layer and token. [Original paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/3a07c3a67cfe50d3236b71fb674c7f30-Paper-Conference.pdf) · [Official implementation](https://github.com/tigerchen52/query_level_uncertainty)

## Main findings

**The value of layer aggregation depends on the configuration.** The capstone audited the released score arrays and replayed all 27 published AUROC entries for three IC variants. A matched ablation then held token weights fixed. Adding layer aggregation changed AUROC by −0.01440 to +0.03629 across eight regularly sized released configurations. A pair-credit bound shows that originally tied positive–negative pairs account for at least half the net corner-to-full-IC gain in three selected comparisons. [Factorial contrasts](results/retrospective/factorial_contrasts.csv) · [Tie-bound derivation](docs/FINAL_RESEARCH_FREEZE.md#proposition-1--lower-bound-on-initially-tied-pair-credit)

![Matched AUROC contrasts for adding layer aggregation and token aggregation, with separate released and capstone cohorts](figures/factorial.png)

**The shared final row attenuates score changes.** Two prospective studies compared raw intermediate readouts (**R0**) with readouts that apply the model's pretrained final RMSNorm (**R2**) to each selected nonfinal state. The model computation, final row, score weights, answers and labels were shared within each study. The final row receives about 72.1% of the layer weight, so exactly the remaining weight multiplies the difference between the intermediate-only scores. Both weighted-AUROC intervals fell inside the prespecified ±0.01 practical margin for canonical-reference ROUGE-L F1 > 0.3. [Held-out results](results/normalization/study_comparison.csv)

| Held-out TriviaQA cohort | Queries | R0 AUROC | R2 AUROC | R2 − R0 (paired 95% CI) |
|---|---:|---:|---:|---:|
| Phi-3-mini-4k-instruct | 2,000 | 0.63753 | 0.63928 | +0.00174 [−0.00564, +0.00901] |
| Qwen2.5-3B-Instruct | 2,000 | 0.66126 | 0.66315 | +0.00189 [+0.00083, +0.00297] |

**Small net AUROC effects can coexist with changes in ranking and coverage.** Retrospective pair accounting found gross credit movement of 7.738% for Phi and 0.926% for Qwen. In each captured query, six cells certified the positive score shift under bounded changes to omitted probabilities. Exact relabeling envelopes distinguished robustness to the observed lexical evaluators from sensitivity to adversarial flips. At the 25% development target, reusing the R0 cutoff increased evaluation coverage by 13.95 percentage points for Phi and 32.05 for Qwen. The integrated coverage identity links mean score shifts to acceptance changes across all numerical cutoffs. [Pair movement](results/retrospective/pair_movement.csv) · [Localization and label results](results/README.md) · [Coverage identity](docs/FINAL_RESEARCH_FREEZE.md#proposition-2--integrated-empirical-coverage-and-mean-score-shift)

![Credit losses, gains and net changes for full IC, intermediate-only and final-row scores in Phi and Qwen](figures/pair-movement.png)

## Reproduce the work

Run this CPU check from the repository root with Python 3.11. It verifies aggregation and query alignment for ten bundled Phi/GSM8K score matrices. Once the dependencies are installed, it runs offline without weights, GPU or credentials.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.6.0' -r tests/requirements-reproduction.txt
PYTHONPATH=src python -m ic_research.reproduction --n 10 --out outputs/reference_replay.json
```

To build the report and publication figures from aggregates, install `report/requirements.txt` and use `sh report/build.sh` with TeX Live. To render just the four figure PDFs, run `python report/publication_figures.py`. Each original held-out study used one NVIDIA T4 in FP16. Saved-job times were 32m 10s for Phi and 21m 36s for Qwen. The detailed guides distinguish checkout-only checks, replay with protected captures and historical GPU execution. [Report build](report/README.md) · [Experiment commands and inputs](experiments/README.md)

## Repository map

| Directory | Contents |
|---|---|
| [`src/`](src/ic_research/) | Reusable Python package for the reproduction replay, Phi and Qwen readouts and Portfolio B analyses |
| [`experiments/`](experiments/README.md) | Contribution-specific methods, scientific specifications and analysis locks |
| [`results/`](results/README.md) | Validated aggregate results and frozen receipts |
| [`figures/`](figures/README.md), [`report/`](report/README.md) | Publication previews, LaTeX source and report build |
| [`tests/`](tests/) | CPU checks and saved-matrix fixtures |
| [`notebooks/`](notebooks/README.md) | Frozen execution notebooks grouped by task and model |
| [`docs/`](docs/README.md) | Scientific scope, reproduction, permissions and migration notes |
| [`upstream/`](upstream/README.md) | Original software, evaluation, README and license |
| [`archive/`](archive/README.md) | Superseded workflows, development records and the exact-path recovery tool |

## Data, limits and attribution

The held-out studies use disjoint reservations from the official TriviaQA train source. Canonical-reference ROUGE-L measures lexical overlap and leaves semantic correctness unresolved. The model, tokenizer, template and evaluation cohorts differ across studies. The comparisons isolate the readout within each model. The release replay has incomplete historical prompt and evaluator provenance, and the later factorial, ranking, localization, label and threshold analyses reuse observed evidence. [Research scope](docs/FINAL_RESEARCH_FREEZE.md)

The report and plots build from aggregate tables. Protected query-level captures, generated answers, hidden states, private keys and model weights used for the held-out studies remain outside Git. Existing historical fixtures and upstream files are subject to their own distribution terms. [Data and permissions](docs/PROVENANCE.md) · [Release checklist](PUBLIC_RELEASE_CHECKLIST.md)

Credit to Chen et al. for IC and the original evaluation, and to the authors of TriviaQA and the model releases used here. The [archived upstream README](upstream/README.md) and [original MIT notice](upstream/LICENSE) accompany the upstream code. Licensing for original capstone materials is pending the author's decision. Cite Chen et al. for IC and [this capstone](CITATION.cff) for the analyses and extensions described here.
