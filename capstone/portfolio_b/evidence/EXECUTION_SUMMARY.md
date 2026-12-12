# Portfolio B execution summary

**Completed on CPU, 12 December 2026 Hong Kong time.** All three essential experiments and both optional CPU analyses passed. The nine released configurations and both independently executed capstone captures are represented. All new comparisons are retrospective and exploratory. The original capstone experiments keep their original endpoints, uncertainty intervals and conclusions. No fresh cohort was reserved or scored.

## Validated descriptive findings

### Incremental discrimination from the weighted layers

The primary contrast is `A(I) − A(F)`. Both scores weight the retained tokens. Full Internal Confidence (`I`) also weights the returned entries, while `F` reads only the final returned entry. Values are on the AUROC scale with paired question-level 95% percentile intervals. The ±0.01 range is the exploratory yardstick from the specification.

| Evidence and configuration | Readout | Questions | `I−F` | Paired 95% interval |
|---|---|---:|---:|---:|
| Released artifact · Phi · TriviaQA | Archived | 9,000 | +0.00342 | [+0.00139, +0.00542] |
| Released artifact · Phi · GSM8K | Archived | 4,000 | +0.00069 | [−0.00022, +0.00160] |
| Released artifact · Llama · TriviaQA | Archived | 9,000 | +0.03629 | [+0.03038, +0.04227] |
| Released artifact · Llama · SciQ | Archived | 9,000 | −0.01440 | [−0.02439, −0.00442] |
| Released artifact · Llama · GSM8K | Archived | 4,000 | +0.00740 | [−0.00275, +0.01750] |
| Released artifact · Qwen-14B · TriviaQA | Archived | 9,000 | −0.00016 | [−0.00091, +0.00063] |
| Released artifact · Qwen-14B · SciQ | Archived | 9,000 | −0.00017 | [−0.00098, +0.00063] |
| Released artifact · Qwen-14B · GSM8K | Archived | 4,000 | +0.00044 | [−0.00213, +0.00324] |
| Released artifact · Phi · SciQ **anomaly** | Archived | **250** | −0.01177 | [−0.02226, −0.00280] |
| Capstone capture · Phi · TriviaQA | R0 | 2,000 | −0.00232 | [−0.01015, +0.00555] |
| Capstone capture · Phi · TriviaQA | R2 | 2,000 | −0.00057 | [−0.00525, +0.00419] |
| Capstone capture · Qwen-3B · TriviaQA | R0 | 2,000 | +0.00077 | [−0.00011, +0.00169] |
| Capstone capture · Qwen-3B · TriviaQA | R2 | 2,000 | +0.00266 | [+0.00114, +0.00430] |

Across the eight regular released configurations, five point estimates are positive and three are negative. Their range is −0.01440 to +0.03629. Five intervals are wholly inside ±0.01. The interval for Llama–TriviaQA is wholly above +0.01. Llama–SciQ shows a negative direction and unresolved practical magnitude. Phi–SciQ is outside that synthesis. Its published replay uses an evaluation slice of 250 questions with a separate 1,000-question development slice. The historical conventional baseline uses a different evaluation slice.

The conditional contrasts show why the two axes need to be evaluated together. For released Llama–TriviaQA, the layer increment is +0.13428 at the last token and +0.03629 with token weighting. The interaction is −0.09800 [−0.10834, −0.08766]. On released Qwen-14B–GSM8K, final-row token weighting improves AUROC by +0.11793 [+0.08191, +0.15285] from top-right, while the weighted layer increment over that final row is +0.00044. Within the capstone captures, three of the four primary intervals are strictly inside ±0.01. Phi R0 misses that criterion by 0.00015 on the lower end.

[Four score cells](factorial_scores.csv) · [All conditional contrasts and intervals](factorial_contrasts.csv) · [Primary forest plot](figures/factorial_primary.pdf) · [Additional contrasts forest plot](figures/factorial_additional.pdf) · [Factorial verification](factorial_validation.json)

### Ranking movement and cancellation

Gains, losses and gross movement below are percentages of available positive–negative pair credit. The net is R2−R0 AUROC. All pair intervals resample paired questions. The transition table gives half credit to ties and retains all nine transitions, including unchanged ties.

| Capstone capture | Readout | Credit gained | Credit lost | Gross movement [95% interval] | Net AUROC change |
|---|---|---:|---:|---:|---:|
| Phi | Full IC | 3.956% | 3.782% | 7.738% [7.268%, 8.237%] | +0.001743 |
| Qwen-3B | Full IC | 0.557% | 0.369% | 0.926% [0.840%, 1.021%] | +0.001886 |
| Phi | Intermediate only | 8.048% | 10.636% | 18.684% [17.840%, 19.521%] | −0.025882 |
| Qwen-3B | Intermediate only | 2.051% | 2.153% | 4.204% [3.869%, 4.568%] | −0.001028 |
| Phi | Shared final row | 0 | 0 | 0 | 0 |
| Qwen-3B | Shared final row | 0 | 0 | 0 | 0 |

In full IC, Phi strictly corrected 39,418 positive–negative pairs and spoiled 37,681. Qwen corrected 5,202 and spoiled 3,442. Among the previously reported all-pair strict reversals, 82,268 of 159,367 for Phi and 10,659 of 19,303 for Qwen were within the same correctness class. Under the frozen decision rules, full-IC Phi meets the criterion for substantial offsetting with a small net change. Qwen has much less gross movement and its interval crosses the 1% yardstick. Both shared-final controls are exactly diagonal. The full-IC paired intervals reproduce the original intervals to within `1e-12`.

[Transition matrices](pair_transitions.csv) · [Pair credit and intervals](pair_movement.csv) · [Pair movement figure](figures/pair_movement.pdf) · [Pair checks](pair_validation.json)

### Six-cell certificate

For each capstone query, preserving the final-row agreement and the six designated cells is sufficient for a strictly positive R2−R0 score difference under every independent `[0,1]` replacement of the omitted nonfinal probabilities. The sharp lower slack is `min(D_C − ε)` over the observed queries. The independent scalar sum and the decimal mass calculation agree with the vectorized calculation.

| Capstone capture | Certified queries | Omitted weight `ε` | Conservative lower slack | Sharp lower slack |
|---|---:|---:|---:|---:|
| Phi | 2,000 / 2,000 | 0.0000891010 | +0.0023617634 | +0.0024497802 |
| Qwen-3B | 2,000 / 2,000 | 0.0001139224 | +0.0001167740 | +0.0002302696 |

[Certificates](localization.csv) · [Weighted contributions](cell_contributions.csv) · [Contribution figure](figures/cell_contributions.pdf) · [Localization checks](localization_validation.json)

### Exact correctness-label sensitivity

The table gives the smallest budget that makes a strictly negative `I₂−I₀` AUROC difference attainable by flips from the original lexical labels. Both original contrasts were positive. These are exact point-estimate extrema on fixed questions and scores. The result does not estimate how many labels are wrong.

| Capstone capture | Any query, variable prevalence | Any query, fixed prevalence | Evaluator disagreement only, variable prevalence | Evaluator disagreement only, fixed prevalence |
|---|---:|---:|---:|---:|
| Phi | 4 | 4 | 4 | 6 |
| Qwen-3B | 13 | 18 | Not reached through 188 | Not reached through 188 |

At 20 unrestricted flips with variable prevalence, the intervals of attainable extrema are [−0.00774, +0.01091] for Phi and [−0.00061, +0.00360] for Qwen. Both actual alternate evaluators still yield positive point estimates in both cohorts. The Phi and Qwen constrained envelopes therefore distinguish worst-case eligible flips from changing wholesale to either observed evaluator. Four synthetic brute-force fixtures and 384 independent pair-count witnesses matched the exact rational optima.

[Exact envelopes](label_sensitivity.csv) · [Selected budgets](label_sensitivity_selected.csv) · [Attainment milestones](label_sensitivity_milestones.csv) · [Observed alternate labels](label_alternatives.csv) · [Envelope figure](figures/label_sensitivity.pdf) · [Label checks](label_validation.json)

### Threshold-estimation uncertainty

At the 25% development target, the evaluation coverage increase when R2 uses the R0 cutoff is +13.95 percentage points for Phi and +32.05 for Qwen-3B. Higher coverage changes which questions are accepted and changes risk comparisons. The two-sample intervals preserve the paired readouts and resample development and evaluation questions independently.

| Capstone capture | Coverage increase | 95% interval, cutoff fixed | 95% interval, cutoff re-estimated |
|---|---:|---:|---:|
| Phi | +13.95 pp | [+12.45, +15.45] pp | [+11.95, +16.05] pp |
| Qwen-3B | +32.05 pp | [+30.00, +34.10] pp | [+2.20, +33.70] pp |

At 25% the forward-transfer increase stays positive in both regimes. For Qwen the cutoff-estimation interval is much wider on the lower side. Reanchored-minus-baseline coverage after cutoff re-estimation is +0.60 [−2.40, +2.60] pp for Phi and −0.10 [−0.85, +4.90] pp for Qwen. All 24 original model/target/policy count cells were reproduced. No interval crossed the invalid-resample suppression threshold.

[All policies and targets](threshold_uncertainty.csv) · [Cutoff summaries](threshold_cutoffs.csv) · [Threshold figure](figures/threshold_uncertainty.pdf) · [Threshold checks](threshold_validation.json)

## Scientific interpretation for critical review

- **Layer contributions are configuration dependent.** The released Llama–TriviaQA result is evidence that the specified intermediate readout can add discrimination even after token averaging. The smaller results elsewhere support scrutiny of the readout in each setting. A final-row score still depends on earlier Transformer blocks. This study did not measure removal of those blocks, latency savings or results under other weights.
- **The two capstone cohorts show different magnitudes of pair movement.** The data support a cancellation interpretation for full-IC Phi under the descriptive rule. They leave open how much of the model-to-model difference is due to prompt, window, question composition or model. The geometric localization claim guarantees the sign of a per-query score change under its box assumptions. The pair decomposition measures the distinct change in ranking.
- **Lexical correctness is measurement dependent.** The label analysis identifies what adversarial flips could do to this observed estimate. It leaves semantic label validity and actual mislabel rates unresolved. The threshold analysis leaves performance on a later or shifted population and deployment risk guarantees unresolved.
- **Prospective decision.** The frozen example of a materially different R0 layer increment across the two capstone configurations did not occur. A new common-cohort study remains outside this run. The available retrospective evidence has no fresh holdout for these new questions.

## Validation, recoveries and reproduction

- Source gates passed **11/11**. All release labels and probability queries aligned literally, stored top-right metadata matched the final cell, and all 27 Table 1 AUROCs matched the published precision. Each capstone record was authenticated on CPU. The evaluator was independently reapplied to all 4,000 saved answers. Original score reconstructions, final-row invariance, and both frozen primary intervals passed.
- The first validation attempt flagged all three released Llama naive-average controls at unrounded precision. The cause was float64 accumulation order. The archived audit flattened the mean and the upstream script performed two successive axis means. All score differences were at most 2.22×10⁻¹⁶ and the largest resulting AUROC difference was 5.97×10⁻⁷. Both arithmetic paths match the published rounding. The audit path also matches its unrounded receipt. No new endpoint uses the naive-average control. This diagnosis resolved the initial blocks before factorial estimation. [Initial gate receipt](attempts/validation-initial.json) · [Final source gate](validation.json)
- The released Llama–SciQ and Qwen-14B–SciQ evaluation subsets each include 9,000 rows over 8,957 distinct exact question strings. Their paired bootstrap used whole question clusters with the original record-level point estimand. All other cohorts used the original class-stratified paired question bootstrap. [Duplicate and alignment audit](validation.json)
- Synthetic checks covered the factorial identities, all nine transition mappings, materialized question resamples, endpoint positivity boundaries, brute-force label extrema and threshold ties/empty acceptance. The early 384-draw benchmark projected about 9.8 seconds per 10,000 draws for four grouped AUROCs at 9,000 records and about 1.0 second for the three dense pair masks at 2,000 records. The complete factorial took about 51 seconds, and all pair decompositions took about 5 seconds on the local CPU. The omitted-cell cancellation diagnostic uses the algebraically equivalent `2 min(positive mass, negative mass)` to avoid nearly equal subtraction. It agrees with the specified formula within `1e-12`. [Benchmark](synthetic_benchmark.json) · [Verification and hash receipt](execution_receipt.json)

A fresh end-to-end replay reproduced all 12 aggregate CSVs and all 12 figure files byte for byte. All six analytical receipts also agreed apart from runtime measurements and private container hashes. The first provenance export used an unavailable NumPy BLAS-reporting API. Finalization was rerun with the supported API and no analytical change. [Replay comparison](reproducibility_check.json)

No unresolved failed check or protocol deviation remained. The final receipt includes software versions, seeds, SHA-256 digests of the frozen specification and source code, and checksums for aggregate evidence. It verifies all 8,470 original source files and capture records again after execution. Protected per-query arrays and exact flip witnesses are kept under the ignored `private/` directory.

To reproduce using the existing environment from the `query_level_uncertainty` repository, choose a fresh ignored run directory.

```bash
MPLCONFIGDIR=/private/tmp/math4995-portfolio-b-mpl \
OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python -m capstone.portfolio_b.run \
  --workspace .. --out outputs/portfolio-b-replay --stage all --optional
```
