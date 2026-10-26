# Research value and decision, v1.0

26 October 2026. User estimates **25–27 days remaining**; exact course submission/presentation dates are not confirmed. Recommendations below preserve time for writing and rehearsal rather than spending the remaining window on GPU execution alone.

## Related work and defensible contribution

Sources were checked against primary publications/code on October 26, rather than treating the October 14 plan's summaries as sufficient evidence.

| Primary source | What is already established | Consequence here |
|---|---|---|
| [Chen et al., ICLR 2026, Figure5 and Appendix D.3–D.5](https://proceedings.iclr.cc/paper_files/paper/2026/file/3a07c3a67cfe50d3236b71fb674c7f30-Paper-Conference.pdf) | Locality varies by task/model; extra datasets and validation-selected decision centers are evaluated. D.4 includes SimpleQA, MuSiQue and TruthfulQA; TruthfulQA uses validation-selected centers. | An alpha sweep, a new center or simply adding another task is not novel by itself. This project keeps the fixed default center rather than selecting one using unsealed labels. |
| [Belrose et al., Tuned Lens](https://arxiv.org/abs/2303.08112), [official unembedding implementation](https://github.com/AlignmentResearch/tuned-lens/blob/main/tuned_lens/nn/unembed.py) | Intermediate readouts can be distorted by representation drift; learned affine translators precede the pretrained unembedding. The code's unembed explicitly applies the model's final normalization before its head. | Normalization-aware projection is established. R2 is a controlled readout alternative, not a new lens, a learned translator or a guarantee of faithful knowledge decoding. |
| [Joshi, Ahmad & Modi, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.742/) | Studies calibration dynamics across depth and interventions on calibration directions. | Confidence-versus-layer plots alone are insufficient originality; this study must retain its fixed-state IC-specific intervention and limits. |
| [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Temperature scaling fits a positive temperature using labeled validation NLL for calibration. | Phi R3's label-free reference RMS scaling is not fitted correctness calibration. Score movement and AUROC robustness do not demonstrate calibrated probabilities. |
| [Lu, Fan & Xu, HyperLens, May2026 preprint](https://arxiv.org/abs/2605.05741) | Proposes fine-grained layerwise confidence trajectories and a cognitive-effort interpretation. | A generic layer-trajectory plot or “difficulty detector” is not a distinct contribution here. This report does not adopt its causal/effort claims. |
| [Ding et al., CVPR Workshops 2020](https://openaccess.thecvf.com/content_CVPRW_2020/html/w1/Ding_Revisiting_the_Evaluation_of_Uncertainty_Estimation_and_Its_Application_to_CVPRW_2020_paper.html) | Separates uncertainty discrimination, calibration and selective risk; changing the underlying predictor/accuracy complicates cross-model metrics. | Report accuracy and accepted errors alongside AUROC. Theoretical statements about complete ROC dominance are not guarantees from two similar scalar AUROCs. |

The proposed contribution is a **controlled diagnosis of what IC aggregation hides or preserves under readout normalization**: unchanged final-state anchoring gives an exact contraction of paired score differences, while empirical AUROC and accepted selections need separate assessment. The elementary decomposition is useful explanatory evidence, not a new mathematical uncertainty estimator or a verified first-in-literature result. The new Phi analyses are post-hoc exploratory. A prospective second architecture can test the empirical pattern rather than merely rediscovering the identity.

## Ranked options for this capstone

Scientific value ranks **B first, C-semantic second, A third**, conditional on an independent reviewer being available for the semantic option. Feasibility ranks **A first, B second**; human-review scheduling makes C-semantic uncertain. C-cross-task ranks last for the present deadline because it adds a new target/protocol before resolving the current measurement question.

| Option | Scientific value / originality | Methodological risk | New GPU allowance | Additional engineering/calendar effort |
|---|---|---|---|---|
| **A. Mechanistic analysis only** | Moderate: makes the existing result interpretable; the paired normalization/decomposition application is more useful than a locality sweep | Low operational risk, but unsealed-test analyses are exploratory and scope stays one model/lexical target | **Zero**, completed here | CPU work completed; ~1–2 days to integrate into dissertation/slides |
| **B. Mechanisms + Qwen3B** — recommended | Highest balanced value: tests generality of weighted robustness versus intermediate/selection sensitivity under predeclared controls | Moderate: architecture/tokenization/labels jointly change; still one dataset and lexical target; negative/inconclusive results possible | Estimated **45–120 active minutes**, reserve 2–4 hours on one T4; contingent on development measurements/quota | ~2–3 days adapter/CPU tests/reservation/lock, ~1 day development + sealed batch logistics, ~1 day independent audit/writing: **4–5 working days**, allow one week calendar |
| **C. Blinded semantic-label audit** | High label-validity value, directly addresses the reconstructed lexical target; audit method itself is established | Reviewer ambiguity, selection/verification bias, inter-rater dependence; Phi-test analysis remains post-hoc | **Zero** with existing answers | ~1–2 days sampling/rubric plus 2–4 days independent annotation/adjudication; depends on two reviewers, not merely coding speed |
| **C. Additional cross-task model study** | Can improve task scope, but adding a benchmark alone has low originality and the original appendix already does this | Higher: new prompting/targets, chance of data-driven task selection, scope creep | Another controlled sample, roughly hours; task-dependent, unmeasured | ~5–10 days including evaluator/protocol validation and write-up; not recommended now |

Do **not** implement B and a new cross-task study together. A semantic audit would be the preferred substitute if the mentor views target validity as the dominant remaining limitation or if Qwen licensing/resources block B. It would require a separate, score-blinded rubric and sampling plan: e.g. a probability sample plus explicitly weighted disagreement strata, two reviewers, ambiguous-case retention and agreement statistics. It would not silently replace automatic labels or convert Phi's already unsealed test into a new confirmatory semantic endpoint. No annotations or additional experiments are undertaken here.

## Recommended bounded next milestone

**GO** for using the completed A analysis in the contribution and taking the [Qwen v0.1 proposal](PROSPECTIVE_REPLICATION_v0.1.md) to the mentor. **Conditional GO** for one Qwen study after approval, implementation and CPU reservation gates. **NO-GO for a GPU launch now**, outcome-driven model/alpha/sample-size selection, or additional cross-task expansion. The current Phase 4A authorization covers preparation/CPU work only.

Allocate at most one week to the complete second-model addition, retaining approximately 18–20 days for the main report, related work, figures and presentation within the user's rough window. Stop expansion if licensing/eligibility/serialization problems are unresolved after the initial 2–3 engineering days, or if development predicts >4 hours test wall time / ≥13 GiB reserved memory. Retain A and the completed Phi result as a coherent capstone; do not switch models after seeing unfavorable Qwen AUROC.

Mentor decisions:

1. Is the contribution framed appropriately as **measurement/aggregation sensitivity**, with B as the one external validation, rather than normalization itself being novel?
2. Approve Qwen3B non-commercial research use and the explicit native six-position/ε10⁻⁶ adaptation, while keeping the lexical target and 128-token generation policy?
3. Approve 100 development + 2,000 fresh test, the same ±0.01 primary paired-AUROC margin, and descriptive intermediate/selection diagnostics, accepting inconclusiveness without expansion?
4. If label validity is the mentor's higher priority, replace B with a separately designed blinded semantic audit rather than adding both now. Confirm exact submission/presentation dates before scheduling execution.

No mentor was contacted and no external message was sent. Private repository artifacts contain aggregate evidence and synthetic prompt fixtures; protected questions, answers, tensors, model files and keys remain outside Git.
