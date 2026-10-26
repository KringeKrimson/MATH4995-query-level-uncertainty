# Phase 4A — estimator mechanism, v1.0

26 October 2026, Hong Kong. **All new analyses here are post-hoc exploratory on the already unsealed Phi test2000.** They neither replace nor reclassify the frozen Phase 3.3 primary result. No inference, new labels, model fitting, alpha selection or changes to authors' code occurred.

## Exact decomposition

Let pᵥ(q,l,t) be the cached common-float32 two-choice P(YES), v∈{R0,R2}, returned entries l=0,…,32, and selected positions t=0,1,2. Entry 0 is embeddings; entry 32 is the already-normalized final returned state. Set aₗ∝exp[−α(l−32)²], bₜ∝exp[−α(t−2)²], each normalized separately. The same α multiplies squared distance on both axes, matching the released `compute_positional_attention(..., w=alpha)` convention; α is not squared again. Naive averaging uses uniform a and b.

Write λ=a₃₂ and define

\[
F(q)=\lambda\sum_t b_t p(q,32,t),\qquad
J_v(q)=\frac{\sum_{l<32,t}a_l b_t p_v(q,l,t)}{1-\lambda}.
\]

The shared final row gives the exact identity

\[
IC_v(q)=F(q)+(1-\lambda)J_v(q),\quad
\Delta IC(q)=(1-\lambda)\Delta J(q).
\]

Consequently |ΔIC|≤1−λ. A sharper query-specific bound is Σ(l<32,t) aₗbₜ|p₂−p₀|; cancellation can make the observed difference smaller. Mean absolute, RMS and maximum absolute score differences between variants shrink by exactly 1−λ **relative to this same-weight, normalized intermediate-only J**. This does not compare IC to uniform intermediate averaging.

At α=1, λ=0.721334906896, intermediate mass=0.278665093104: a **72.13% reduction** in these difference magnitudes relative to J. Token weights are [0.013212887, 0.265387929, 0.721399184]; the shared top-right cell alone receives 0.520370413423. The last intermediate entry receives 0.265364282446, the preceding one 0.013211709673. Thus J at α=1 is itself concentrated near the final layer, rather than averaging all intermediate representations equally.

F is shared **between variants**, not constant across queries. Adding this query-dependent anchor can change orderings. There is no deterministic AUROC, rank-correlation or accepted-set-churn bound proportional to 1−λ. The code includes a counterexample to universal rank invariance. This is an algebraic mechanism in the estimator; it is not a causal intervention on knowledge representations in the backbone.

## Fixed exploratory attenuation diagnostics

The requested α values were fixed before this new computation: 0.5, 1, 2, plus naive. Centers, cached probabilities, labels and queries stay fixed. Across α values **both token weights and relative intermediate-layer weights change**, so cross-alpha changes cannot be attributed solely to λ. No winning alpha is selected. All AUROCs below are descriptive point estimates; no new confirmatory intervals or tests are asserted.

| Aggregation | Final mass λ | Mean abs ΔIC | Mean abs ΔJ | IC R0 / R2 AUROC | J R0 / R2 AUROC | IC / J churn at 25% |
|---|---:|---:|---:|---:|---:|---:|---:|
| α=0.5 | .570348 | .187868 | .437256 | .641962 / .641102 | .643487 / .623347 | 17.6% / 31.4% |
| α=1 | .721335 | .122087 | .438112 | .637533 / .639276 | .642621 / .616739 | 13.2% / 31.6% |
| α=2 | .880537 | .049236 | .412141 | .637311 / .636541 | .639494 / .614102 | 7.0% / 28.8% |
| Naive | .030303 | .098845 | .101934 | .647471 / .605520 | .645342 / .599503 | 32.4% / 34.2% |

J uses the corresponding aggregation's layer/token weights, renormalized after removing the final row. Naive J is the uniform mean of 32×3 nonfinal cells. Top-quarter selection has k=500; churn=1−overlap/500, using the existing SHA256 seed/source-ID tie rule independently of labels.

At α=1, R0/R2 intermediate-only AUROC changes by **−0.025882**, while IC changes by **+0.001743**. Intermediate-only Spearman is **0.815595**, with **383,998** strict pair reversals; IC Spearman is **0.957749**, with **159,367** reversals, out of 1,999,000 query pairs. Maximum absolute difference contracts from **0.920095** to **0.256398**. Full rankings, ties, accepted errors and weights appear in [comparison.csv](evidence/comparison.csv) and [mechanisms.json](evidence/mechanisms.json).

Increasing locality reduced aggregate churn over these three fixed values, but that is an empirical observation, not a theorem. The direction and size of AUROC changes are also empirical. The negative J contrast is specific to this lexical target and selected readout; it does not establish that intermediate normalization destroys knowledge or that raw readouts are universally better.

![Exploratory attenuation diagnostics](figures/attenuation_and_sensitivity.png)

## Saturation and scope of the explanation

R0 has 7,734 exact endpoints (five zeros, 7,729 ones) among 198,000 cached probability cells; R2 has 1,255 (all ones). The common final row has none here, so removing it leaves the endpoint counts unchanged but changes their denominator. At α=1, the **mean aggregate weight mass** on endpoints is 3.9916% for R0 and 0.0110% for R2; in J it is 14.3240% and 0.0396%. Weighting changes how much endpoint cells contribute; it does not remove the original sigmoid saturation. No aggregate score ties occur in the eight reported score pairs. Earlier Phase 3.3 margin/probability audits remain the evidence for finite-precision tie effects; this analysis does not recompute sigmoid or pretend endpoints reveal full-vocabulary confidence/calibration.

The empirical pattern supports an anchored-aggregation explanation for small IC AUROC sensitivity alongside substantial intermediate and selection sensitivity. It does not prove that the common final row is the sole cause of the AUROC result: correlations with labels, cancellations and query-specific ranks also matter. Naive aggregation changes the entire layer/token weighting, not only removal of the anchor.

## Validation and relation to existing work

All 2,000 queries pass independent scalar `math.fsum` decomposition and bounds. Internal maximum errors are 2.22×10⁻¹⁶; a separate program using the authors' weight function and scalar reductions differs by at most 5.55×10⁻¹⁶. Rank-sum and positive/negative pairwise AUROCs agree within 10⁻¹². Original α=1 and naive scores, confirmatory contrast and accepted-set churn reproduce the frozen results. Manifest order and labels match. Fifty-eight protected files/cache inputs retain their hashes. [Independent validation](evidence/independent_validation.json).

The original paper already studies locality (Figure 5, Appendix D.3), additional tasks and validation-selected centers (D.4–D.5). A small alpha sweep alone repeats that work. The normalization-specific addition here is the **paired, fixed-state shared-final decomposition**, exact score-difference attenuation, and the separation of intermediate readout sensitivity from aggregate AUROC/selection behavior. The mathematics is elementary and is not claimed as a new uncertainty estimator or a priority result. Normalization-aware logit lenses and layerwise calibration also precede this project; see [literature and research value](RESEARCH_VALUE.md).

The original held-out claim remains: R2−R0 IC AUROC +0.001743, 95% CI [−0.005644,+0.009007], inside its predefined ±0.01 margin. New exploratory analyses do not upgrade that claim to other weights, models, tasks or semantic correctness.
