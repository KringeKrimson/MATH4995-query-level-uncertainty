# Exploratory CPU findings — 10 November 2026

**All new results below are post-hoc exploratory on already unsealed Phi/Qwen outcomes.** They neither replace the original held-out results nor provide a new confirmation or deployment guarantee. There was no pretrained inference, parameter optimization, new annotation or score/label/cohort modification.

## 1. Similar ranking does not make numerical thresholds interchangeable

For each model and readout, choose the `ceil(c*n_dev)`-th largest development score as the numerical threshold; accept evaluation scores≥threshold. Targets are fixed at 25/50/75%. Development correctness labels never enter threshold construction. Numerical ties would be retained, not silently split to manufacture coverage; each actual development/evaluation weighted-score vector is tie-free.

The25% target is the natural connection to the existing top-quarter diagnostics, not a risk target. All directions/targets are retained in [threshold_transfer.csv](../../results/threshold-stability/threshold_transfer.csv).

| Model /development threshold source | Threshold | Applied score | Evaluation accepted /2,000 | Coverage | Accepted lexical errors | Conditional lexical risk |
|---|---:|---|---:|---:|---:|---:|
| Phi /R0 |.655861|R0|477|23.85%|173|36.27%|
| Phi /R0 |.655861|R2|756|37.80%|296|39.15%|
| Phi /R2 |.721619|R0|289|14.45%|103|35.64%|
| Phi /R2 |.721619|R2|489|24.45%|173|35.38%|
| Qwen /R0 |.212474|R0|413|20.65%|182|44.07%|
| Qwen /R0 |.212474|R2|1,054|52.70%|553|52.47%|
| Qwen /R2 |.284845|R0|303|15.15%|124|40.92%|
| Qwen /R2 |.284845|R2|411|20.55%|179|43.55%|

Reusing the R0 threshold on R2 adds279 accepted Phi questions and641 Qwen questions, with no removals at this point. The corresponding increases in accepted lexical errors are123 and371. These are additional empirical decisions/errors at **different coverage**, not an estimate that R2 has worse ranking or intrinsically worse accepted-answer quality.

On every one of the2,000 evaluation queries per model, R2 weighted IC exceeds R0. Minimum paired increases are0.002540 (Phi) and0.000345 (Qwen). This observed samplewise dominance implies nesting of the two accepted sets for **every fixed numerical threshold on these samples**. It does not imply this property for all prompts, models, datasets or future questions, nor that every individual intermediate probability increased.

![Numerical threshold transfer and controls](../../results/threshold-stability/figures/threshold_transfer.png)

Constructing an R2-specific development threshold brings coverage close to the R0-policy baseline, not necessarily to exactly 25%. Qwen development n=100 supplies only 25 retained development questions at that target; ordinary finite-sample/calibration-distribution variation matters. Scores and labels are separate from sampling uncertainty; no formal guarantee or confidence interval is claimed here.

Reanchoring also does not force identity equality. At 25%, Phi's477 R0 accepts and489 R2 accepts overlap on 424, giving118 differing binary decisions and Jaccard0.7823. Qwen's413/411 sets overlap on 409:6 differing decisions, Jaccard0.9855. These unequal-size policy comparisons differ from the earlier fixed500/500 top-quarter churn. [Reanchored set diagnostics](../../results/threshold-stability/reanchored_selection.csv).

Coverage and accepted-set comparisons do not use correctness labels. Recomputing conditional errors under strict-alias EM and maximum-alias ROUGE leaves those coverage/selection findings unchanged but changes risk levels, as expected. [Automatic-target sensitivity](../../results/threshold-stability/evaluator_sensitivity.csv). No semantic labels are invented.

## 2. Fixed-coverage controls and metric redundancy

| Model | Weighted R0 /R2 AUROC (original values) | AURC R0 /R2 | R2−R0 AURC | Fixed25% lexical errors R0 /R2 |
|---|---:|---:|---:|---:|
| Phi |.637533 /.639276|.425296 /.424284|−.001012|187 /179|
| Qwen |.661261 /.663147|.505677 /.503827|−.001850|221 /219|

These AURCs use the explicit finite-sample right-step convention `mean_k(cumulative_errors_k/k)`, k=1, …, n. Low-coverage errors receive substantial weight; no AURC practical margin or equivalence claim is introduced. Original fixed-quarter errors/churn replay exactly. Other fixed coverages are retained in [fixed_coverage.csv](../../results/threshold-stability/fixed_coverage.csv).

![Risk–coverage controls](../../results/threshold-stability/figures/risk_coverage.png)

AUGRC is included as a **redundancy check**, not another successful experiment. For these tie-free scores, trapezoid integration of `(coverage, cumulative_errors/n)`, including(0, 0), gives exactly

`AUGRC = error_rate²/2 + error_rate*(1−error_rate)*(1−AUROC)`.

This is the known binary-failure identity in [Traub et al., Eq 7](https://arxiv.org/html/2407.01032v2#S3). Since labels/accuracy are fixed between R0/R2, AUGRC adds no independent ranking information. Scalar AUROC, AURC and a specific operating point answer different questions; no one statistic is treated as universally sufficient. [Ranking summary](../../results/threshold-stability/ranking.csv).

## 3. Independently varying the shared final-row contribution

Define `F` as the unit-mass, original-token-weighted final row and `J_v` as the original alpha1 nonfinal contribution renormalized to unit mass. The new controlled aggregation is

`S_v(lambda) = lambda*F + (1−lambda)*J_v`.

F here is a unit-mass mean; Phase 4A used F for the already weighted final contribution. The identities agree after accounting for that notation. Token weights and all **relative nonfinal-layer weights** stay unchanged. At the original mass lambda_orig=0.721334906896 this reconstructs the frozen IC. At lambda=0 it is the already reported J; at lambda=1 both variants are the same final-row score. That final-row average is **not** the single top-right cell. Uniform naive averaging is another construction and is not recreated simply by setting lambda=1/number_of_entries.

Exactly, `S_R2−S_R0=(1−lambda)*(J_R2−J_R0)`. Contraction of score magnitudes and equality at lambda=1 are algebra, not empirical achievements. The query-dependent F is not a universal constant and can change rankings. For a pair, let `g=S_R0(i)−S_R0(j)` and `d=(S_R2−S_R0)(i)−(S_R2−S_R0)(j)`. A strict reversal requires `g*(g+d)<0`, hence `abs(g)<abs(d)`. This is a necessary gap condition, not a guarantee or an AUROC/risk bound.

| Fixed final mass | Phi ΔAUROC /top-quarter churn | Qwen ΔAUROC /top-quarter churn |
|---|---:|---:|
|0 (J endpoint)|−.025882 /31.6%|−.001028 /11.0%|
|.3|−.002501 /20.4%|+.002677 /2.6%|
|.6|+.002256 /14.4%|+.002020 /1.8%|
|Original .721335|+.001743 /13.2%|+.001886 /2.8%|
|.9|−.000569 /6.0%|+.000994 /1.6%|
|1 (shared-final endpoint)|0 /0%|0 /0%|

All12 fixed points, rather than a selected winner, are in [lambda.csv](../../results/threshold-stability/lambda.csv). Phi's AUROC contrast changes sign; Qwen's churn rises between.6 and.7 despite greater final mass. These observations and synthetic counterexamples rule out a general monotone-ranking conclusion. The old alpha analysis did not isolate this intervention, because it changed token and relative intermediate weights simultaneously.

![Fixed-weight final-row intervention](../../results/threshold-stability/figures/final_mass.png)

At the original mass the necessary margin condition marks 321,694 Phi pairs as vulnerable versus 159,367 actual strict reversals; Qwen 188,187 versus 19,303, out of 1,999,000 pairs. The bound can be loose; it is not a separate useful certificate of selective risk. These are label-free ranking diagnostics, not evidence about hidden knowledge or a new normalization method.

## 4. Calibration screen, not a third extension

Interpreting IC as P(lexical correctness) gives:

| Model/readout | Mean IC | Lexical accuracy | Brier | Binary-event ECE10 |
|---|---:|---:|---:|---:|
|Phi R0|.4583|.4700|.24390|.08761|
|Phi R2|.5804|.4700|.25093|.11726|
|Qwen R0|.1966|.3710|.25589|.19530|
|Qwen R2|.2503|.3710|.25057|.17996|

R2 moves the raw proper-score diagnostics in different directions across models. This does not identify a universal calibration improvement, and Brier/NLL combine discrimination with calibration. ECE is a biased/binned diagnostic; mean score matching prevalence is insufficient calibration. We use10 fixed equal-width bins of IC itself, not the authors' top-label ECE. A synthetic example has top-label ECE0 but binary-event ECE.2, illustrating a distinction already recognized in the earlier audit. No calibrator is fitted or evaluator switched. [Full raw screen including fixed-clipped NLL](../../results/threshold-stability/calibration_screen.csv).

## 5. Validation, provenance and limits

The calculation joins the exact manifest order, verifies 4,600 distinct development/evaluation IDs and question hashes, reproduces the original AUROCs/decomposition and preserves 233 protected prior files/inputs. Phi F/J are reconstructed directly from its validated probability cache. Qwen J comes from its validated scalar table; F is inferred separately from each variant and checked equal within 1e−12, relying on Phase 4D's prior complete final-row/state audit. This is scalar/probability replay, not a new hidden-state projection or model execution.

Independent verification uses positive/negative pair counts for baseline and all 48 lambda AUROCs, harmonic error contributions for AURC, scalar threshold/set calculations and explicit counterexamples for monotone scale changes, empty acceptance, ties, nonmonotone lambda behavior and small score/large-AUROC changes. Maximum AUROC/policy/scalar-mixture disagreement is0; harmonic AURC disagreement≤1.67e−16. [Independent validation](../../results/threshold-stability/independent_validation.json); [full provenance and aggregate values](../../results/threshold-stability/summary.json).

Principal limits: all new analyses are post-hoc; no new confirmatory CIs, formal risk bounds or optimized settings are reported. Development samples are small and per-model sizes differ. Official train cohorts, shared task and lexical correctness remain limited proxies. Multiple coverages/masses are descriptive and cannot be presented as selected best performance. Raw score movement is not correctness calibration, causal architecture isolation or a change in generated answers. Empty acceptance would have undefined conditional risk, not zero risk. No newly sealed test is created by these calculations.

CPU replay from the repository root:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python capstone/phase5/analyze.py --out outputs/phase5-replay
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python capstone/phase5/validate.py --analysis outputs/phase5-replay
MPLCONFIGDIR=/private/tmp/math4995-phase5-mpl .venv/bin/python capstone/phase5/plot.py --analysis outputs/phase5-replay --out outputs/phase5-replay/figures
```

All private input and curve arrays remain under ignored `outputs/`; committed CSVs/JSON contain aggregate diagnostics and file hashes only. Full rank-by-rank labels/scores and IDs are not exported. No private key is needed. Original authors' code, Phase 3–4 source/locks, cohort files, saved scores/labels and results are unchanged. The bounded investigation is complete; no further experiment is selected from these curves.
