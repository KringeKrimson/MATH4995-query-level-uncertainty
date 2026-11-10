# Research extension selection — 10 November 2026

**Choose B: selective-policy stability under a controlled readout change. Include A only as one complementary mechanistic analysis. Both bounded CPU analyses are now complete. Stop experimental expansion and integrate them into the November 24 presentation.**

Candidate letters A–E follow the November 10 request. This is an exploratory addition to completed Extension G;the old October 14 fallback D meant risk-certified selective prediction, not the semantic-audit candidate D used here. Neither completed primary result is renamed or reclassified.

The precise question is: **Does the practically small R0/R2 weighted-IC AUROC difference imply that the two scores can be substituted in the same accept/reject policy? If not, how much is explained by numerical score movement versus changes in ordering and selected questions?**

This recommendation was recorded in [the investigation specification](investigation_spec_v1.json) before computing the new diagnostics. It is an independent research judgment, not an outcome-selected model/parameter choice. All analyses conceived here on the previously unsealed cohorts are **post-hoc exploratory**. The specification does not restore an untouched holdout.

## What is already complete

The original Phi R0–R3 study, prospective Qwen R0/R2 validation, shared-final decomposition, Phi alpha 0.5/1/2 and naive analyses, intermediate-only comparisons, saturation/ranking diagnostics and fixed top-quarter selections are complete. Their original inferential classifications remain unchanged. The October 13 audit already replayed released-data top-label ECE and identified its distinction from event calibration. Repeating these under new names is not an extension. [Detailed audit and primary literature](AUDIT_AND_LITERATURE.md).

The missing operational comparison is **same numerical threshold versus same coverage**, with readout-specific development thresholds as a control. This is not the earlier fallback D's formal risk-certification study. Our thresholds target coverage using scores alone, not correctness labels or risk targets.

## Ranked assessment

These are qualitative research judgments, not measured utility scores. All seven requested criteria inform the ranking.

| Rank | Candidate | Contribution/originality and relevance | Interpretability/validity | Engineering, compute and time | Presentation value / decision |
|---|---|---|---|---|---|
| **1** | **B: selective-policy stability** | High relevance; moderate, application-specific originality. Tests whether the completed robustness result extends to decisions, with a scale control. | Clear controlled comparison; coverage findings need no correctness labels. Limited to exploratory cohorts and empirical policies. | Existing scalar scores, no GPU, a few CPU seconds; audit/write-up within 1–2 days. | Strong: similar AUROC, different decision counts, and a simple control. **Primary.** |
| **2** | **A: vary final-row mass alone** | Moderate incremental value; separates the anchor from the confounded alpha sweep. Algebra itself is elementary and already partly established. | Fixed conditional weights isolate an aggregation intervention; it is not a causal intervention on model knowledge. | Existing scores/probabilities; no GPU; one additional figure. | Explains the primary study; **bounded complement**, not a new estimator or optimal-lambda search. |
| **3** | **D: blinded semantic-label audit** | Potentially the strongest improvement in construct validity. Annotation itself is established. | Strong if independently blinded and probability-sampled; vulnerable to incomplete references, factual ambiguity and reviewer dependence. | Two reviewers, roughly200 model-answer pairs, perhaps6–12 person-hours plus scheduling/adjudication. These are planning estimates. | Valuable but a different endpoint; a small audit cannot establish a ±.01 AUROC effect. Substitute for A only if the mentor prioritizes label validity and reviewers are available. **Do not append it now.** |
| **4** | **C: probability calibration** | Relevant, but calibration and normalized lenses have extensive precedent; new raw Brier/ECE values alone are modest contribution. | IC is not guaranteed to be P(greedy correctness). Proper scores mix calibration and discrimination; bins and labels affect interpretation. | Raw diagnostic screen completed; fitting/calibrator comparison would add choices, especially with Qwen dev n=100. | Keep a short diagnostic/limitation, not a third study or recalibration-method competition. |
| **5** | **E: rank-margin sensitivity certificate** | A useful alternative mathematical question: which baseline gaps are too small to protect ordering? Generic perturbation arguments are established. | The necessary gap bound is valid but loose and does not certify selective risk. | Very cheap; already included as an A validation diagnostic. | A separate extension would duplicate the mechanism section under a new name. **Absorb, do not expand.** |

D ranks below A on the deadline-adjusted recommendation, not because semantic validity is unimportant. B is preferred because its main coverage/decision finding survives the lexical-target concern and directly tests a practical interpretation of the completed result. A complements that question without requiring annotation, another model or new outcome collection.

## What the completed exploration adds

At a threshold constructed to accept25% of development questions:

| Model | R0 threshold on R0 evaluation | Same threshold on R2 evaluation | R2-specific development threshold on R2 evaluation |
|---|---:|---:|---:|
| Phi |23.85%|37.80%|24.45%|
| Qwen |20.65%|52.70%|20.55%|

The comparison is paired on the same2,000 evaluation questions per model. Cross-variant numerical reuse changes coverage by **+13.95 and+32.05 percentage points** relative to same-threshold R0. These are not deviations computed against an assumed perfect25% evaluation target. Qwen's same-variant coverage already differs from25%, consistent with finite development-sample variation.

Reanchoring approximately restores baseline coverage, but not necessarily selected identities: Phi's reanchored sets differ on 118/2,000 decisions; Qwen's differ on 6/2,000. Lower or higher risk at unequal coverage is not evidence of intrinsically better ranking. Full risk–coverage curves and the lambda control make this distinction visible. [Results, controls and limitations](EXPLORATORY_FINDINGS.md).

**Defensible added claim:** on these existing cohorts, intermediate readout normalization preserves weighted discrimination approximately while making numerical thresholds noninterchangeable; the shared final anchor explains score contraction but does not itself establish operational robustness. This is new evidence for this controlled IC comparison, not a claim to invent selective prediction, calibration, normalized readouts or weighting sensitivity.

## Minimal design, resources and stopping rule

Reuse only Phi development500/evaluation2000 and Qwen development100/evaluation2000. Keep both models' saved R0/R2 scores, answers, labels, cohorts and original aggregation fixed. Set numerical thresholds from development score quantiles at targets25/50/75%, retain all four source→score transfers, and report coverage, accepted counts/errors, conditional lexical risk and set identity. Compute fixed-coverage curves separately. Use a fixed12-point lambda grid with token and relative nonfinal-layer weights unchanged; retain the original weight as an explicit control. Do not select a winner.

The measured main CPU analysis took **0.67 s** and peaked at **176 MiB** on this machine, excluding startup, literature review, plotting and independent verification. GPU use is **zero**. Existing saved scalar/probability artifacts suffice; no private key or pretrained model loading is needed.

Stop after the declared tables, three figures and independent validation. Stop immediately if manifest order, original-score parity or protected-file hashes fail; do not repair science to make the analysis pass. Do not tune a threshold to evaluation labels, choose lambda from observed AUROC, expand samples or launch another study for a preferred result. These stopping conditions have passed; no further computation is needed for the recommendation.

No new confirmatory claim is necessary for this capstone addition. A future prospective policy claim would require a newly reserved untouched cohort and a frozen policy endpoint before answers/outcomes are inspected; neither reshuffling these records nor calibration/evaluation separation alone recreates prospectivity. No such cohort or GPU work is recommended within this task.

## Report and November 24 presentation

Use the original held-out normalization result as the primary evidence. Add an explicitly exploratory subsection, **“Discrimination stability versus policy stability.”** Present the threshold figure first, the risk–coverage control second, and the fixed-weight lambda panel as explanation. Retain the same two architectures/one task/lexical target limits. Do not describe the extra analyses as independent confirmation or general deployment guarantees.

For slides, use at most two additional slides: one coverage-transfer table/plot and one mechanism-plus-limitations panel. Explain that changing a score requires checking its operating threshold even when AUROC barely moves. Keep the semantic-label audit as a limitation/future-work option, not an uncompleted promised result. Freeze this addition now, leaving November 11–23 for writing, mentor feedback, slide integration and rehearsal ahead of **November 24, 2026**. No manual authentication, annotation or GPU action is needed for the chosen work.
