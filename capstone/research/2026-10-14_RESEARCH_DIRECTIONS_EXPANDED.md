# MATH4995 — Expanded Research Directions

**Research cutoff: 14 October 2026.** This includes available October 2026 work up to today, not papers that might appear later this month.  
**Starting point:** reproduce Phi-3-mini-4k-instruct (“Phi-3.8B”) on TriviaQA, with top-right P(YES), naive averaging and Internal Confidence (IC).  
**Scope:** literature review, code inspection and experiment design. No extension experiments were implemented or run. The PowerPoint and speaking script were not modified.

## Recommendation and what changed

**Primary: G — a controlled study of normalization and score scaling in IC’s intermediate readouts.** Ask whether conclusions about aggregation and layer locality survive reasonable, predefined changes to the readout while the model, queries, hidden states and correctness labels remain fixed. The contribution would be an empirical diagnosis supported by elementary mathematics, not “a new normalized IC formula.”

**Conservative fallback: D — selective prediction with independently calibrated risk thresholds.** Compare the three reproduced scores on actual retained-answer error and coverage, including finite-sample uncertainty and a clearly limited risk certificate. This needs no additional GPU inference if the baseline scores and labels are cached. Neither risk–coverage curves nor the certification method would be new; the contribution would be a careful IC-specific operating-point evaluation.

This **changes the earlier recommendation of B, with A as fallback**. B remains valuable, but literature already addresses question-side shortcuts and self-versus-peer prediction closely. Its strongest interpretation requires controls beyond one-model correlation. A also remains feasible, but the paper already studies locality and validation-selected centers. G offers a narrower, more identifiable question on the exact initial reproduction; D gives a more useful low-compute fallback than another center sweep.

**Novelty qualification:** no candidate below has verified field-wide novelty. I verified specific precedents and differences from them. “Unanswered” means not resolved by the original paper or the primary sources examined here; it is not a claim that no other paper answers it. The ranking favors a defensible undergraduate contribution over an ambitious claim of a new method.

## 1. Evidence that constrains the choice

### Original paper and implementation

The reference is the supplied 20-page [ICLR 2026 conference paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/3a07c3a67cfe50d3236b71fb674c7f30-Paper-Conference.pdf). Code observations refer to author revision **`5c15b32a6f9f36688098d0a749cb68bad11e9f23`**; saved outputs refer to dataset revision **`450e7712dd880b165a0de4e20d8bb5476d28e4d2`**. The existing [reproducibility audit](/Users/sushobhanrai/Documents/ChatGPT/MATH4995/REPRODUCIBILITY_AUDIT.md) and [A/B/C evaluation](/Users/sushobhanrai/Documents/ChatGPT/MATH4995/RESEARCH_EXTENSION_EVALUATION.md) provide the longer provenance record.

| Verified fact | Implication for research design |
|---|---|
| §3.1, p. 4 defines answerability through greedy-decoding correctness as a pragmatic knowledge-boundary proxy. | A correctness score does not automatically measure epistemic uncertainty, robust knowledge or the benefit of more computation. |
| §3.2, pp. 5–6 aggregates binary YES/NO readouts with attenuated layer/token weights. Main settings use the final layer/final token center and α = 1. | Reproducing this construction is the starting point, not the contribution. |
| Table 1, p. 7: Phi–TriviaQA AUROC × 100 is **64.9 top-right, 64.1 naive average, 64.7 IC**. | Do not design a project around explaining an IC advantage that is absent in the proposed initial setting. |
| Figure 5 and Appendix D.3–D.5 already examine locality, center variation and validation-selected centers. | A plain α/center sweep repeats published analysis. Labeled selection is not a wholly data-free default. |
| Figure 6 already evaluates efficient RAG and model cascading. | “Use IC to route to RAG” alone is not an extension. The extra question must concern utility, harm, calibration or another unresolved property. |
| Table 2, p. 8 lists IC **66.8 AUROC / 0.3 s**, but MSP **68.5 / 25.1 s**. | IC is cheap and competitive, not the best discriminator in that table. The prose’s “best AUROC” is inconsistent with its table. |
| The released `run_ic.py` PRR calculation uses normalized ROC-AUC against a random-score reference. | It is not a substitute for directly computing prediction–rejection/risk–coverage behavior. Correcting that implementation is reproduction work, not scientific novelty. |

Relevant pinned code: [readout and aggregation](https://github.com/tigerchen52/query_level_uncertainty/blob/5c15b32a6f9f36688098d0a749cb68bad11e9f23/ql_uncertainty/internal_confidence.py#L55-L113), [metric calculations](https://github.com/tigerchen52/query_level_uncertainty/blob/5c15b32a6f9f36688098d0a749cb68bad11e9f23/eval_ql_uncertainty/run_ic.py#L39-L62), [released data](https://huggingface.co/datasets/Lihuchen/query-level-uncertainty/tree/450e7712dd880b165a0de4e20d8bb5476d28e4d2).

### Closest literature found in the broader search

These are specific precedents, not a list of papers assumed to establish the proposed IC experiments.

| Prior work | Verified relevant result or design | Consequence |
|---|---|---|
| [Ding et al., CVPR Workshops 2020](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w1/Ding_Revisiting_the_Evaluation_of_Uncertainty_Estimation_and_Its_Application_to_CVPRW_2020_paper.pdf), §3 / Theorem 1 | Evaluates risk–coverage; at equal classifier accuracy, full ROC dominance and risk–coverage dominance correspond. | D cannot claim to introduce selective evaluation. Scalar AUROC still need not determine behavior at a particular coverage. |
| [Angelopoulos et al., Learn Then Test, 2021](https://arxiv.org/pdf/2110.01052), §3.2 | Uses binomial testing and multiple-testing control for selective classification risk. | D’s certificate should instantiate established statistics, not present a new theorem. |
| [Traub et al., 2024](https://arxiv.org/html/2407.01032v2), §2–3, Appendix A.1 | Analyzes limitations of AURC and relates AUGRC to failure AUROC and accuracy. | Replacing AUROC with any single area metric is not automatically a better scientific evaluation. |
| [Bakman et al., ACL 2025](https://aclanthology.org/2025.acl-long.1429.pdf), §3–6 | Examines threshold sensitivity, query transformations, long-form answers and score ensembles across 19 uncertainty methods. | Generic threshold/prompt robustness questions are already studied; an IC-specific controlled protocol is needed. |
| [Mahaut et al., ACL 2024](https://aclanthology.org/2024.acl-long.250/) and [ProSA, Zhuo et al., 2024](https://arxiv.org/abs/2410.12405) | Study confidence reliability/robustness and prompt sensitivity, respectively. | E is not a discovery that language models are prompt-sensitive. |
| [Kim & Kang, May 2026 preprint](https://arxiv.org/html/2605.27752v1), main protocol comparisons and limitations | Shows confidence measurements depend on answer provenance, readout and context. It is not a complete study of self-assessment wording. | Supports controlling the measurement protocol; does not already establish IC’s terminal-token sensitivity. |
| [Santilli et al., ACL 2025](https://arxiv.org/html/2504.13677v2), §3–4 | Shows evaluation labels and uncertainty scores can interact with response length and change conclusions. | F has a direct broad precedent. The effect must be measured for IC rather than presumed. |
| [Srey et al., June 2026 preprint](https://arxiv.org/html/2606.27679v1), §3.1–3.4 | Factorizes probe evaluation across representations, elicitation, annotation and transfer. | Annotation and representation choices are already recognized scientific variables. |
| [Belrose et al., Tuned Lens, 2023; version updated 2025](https://arxiv.org/html/2303.08112v6), §2–3 | Defines normalized logit-lens readouts and motivates learned translators by intermediate representation drift. | Normalizing intermediate states is established. G must study IC’s conclusions, not claim normalization itself is novel. |
| [Joshi, Ahmad & Modi, EMNLP 2025](https://arxiv.org/html/2511.00280v1), §4–5 | Uses normalized intermediate projections to study layer-wise calibration and calibration interventions. | Layer-dependent confidence/calibration is also established; G needs its fixed-state, IC-aggregation controls. |
| [Lu, Fan & Xu, HyperLens, May 2026 preprint](https://arxiv.org/html/2605.05741v1), §3–5 | Studies richer layer-wise confidence trajectories and difficulty, with results conditional on explicit assumptions. | A generic confidence-versus-depth or difficulty plot is insufficient novelty for G or B. |
| [Qian et al., July 2026 preprint](https://arxiv.org/html/2607.24010v1), §3–5 | Directly evaluates retrieval’s marginal correctness benefit, harm, matched budgets and threshold transfer. | H’s broad decision-theoretic question is already answered as a research formulation. |
| [Beyond Self-Knowledge, July 2026 preprint](https://arxiv.org/html/2607.25600v1), retrieval-usefulness experiment | Tests whether elicited uncertainty predicts the usefulness of retrieval. | “Predict retrieval usefulness instead of correctness” is not, by itself, a new contribution. |
| [Two Axes of LLM Abstention, July 2026 preprint](https://arxiv.org/html/2607.08456v1), §2 and selective-policy study | Distinguishes incorrect answers from unanswerable questions and studies separately certified risks. | Failure decomposition and risk certificates already have especially close LLM precedents. |

Searches included the paper title and IC with normalization/RMSNorm, logit lens, prompt robustness and risk–coverage; broader searches covered annotation, routing utility, quantization and decoding. The exact matched-readout experiment in G was not established in these sources. This is a **promising novelty possibility**, not a verified priority claim. Recent arXiv work is treated as a preprint unless a venue is independently verified.

## 2. Common experimental discipline and resource assumptions

All proposed experiments begin **after** a working baseline reproduction. Resolve prompt-window extraction, layer indexing, YES/NO token IDs and label procedures first. In particular, a 32-block Phi model can return **33 hidden-state entries including embeddings**; this is not evidence of 33 transformer layers. The audit also found a random-score overwrite in the released RAG script and a falsey-zero center-index issue. Repairing those is necessary implementation work, not an extension.

Keep the answer-generation prompt separate from the self-assessment prompt. Unless the experiment explicitly changes the answer policy, reuse the same greedy answers and correctness labels across score variants. Cache stable query IDs, full prompts/token IDs, generated answers, reference aliases, score margins, selected-position indices, software/model revisions and precision. Previously examined released data can support exploratory analysis, but reshuffling them does not turn them into an untouched confirmation set.

For fresh confirmation, reserve queries not used to debug reproduction, split before inspecting outcomes, and avoid exact duplicates across partitions. Where feasible, separate shared entities or question templates across partitions. Use paired estimates because methods score the same queries. Cluster-bootstrap confidence intervals where entities/templates create dependence, and state the sampling unit. Do not call an inconclusive interval a meaningful null result.

**Compute estimates below are planning allowances, not benchmarks.** Phi at 16-bit precision has roughly 7.6 GB of weight storage before runtime overhead. A single **16 GB GPU may suffice for short prompts and batch size one; 24 GB gives useful headroom**. No multi-GPU training is proposed. In the later implementation phase, time a 50-query pilot and estimate total cost as `queries × measured time`, including loading and output handling. Long contexts, full-vocabulary intermediate projections and sequential Python processing can substantially change runtime. Do not alter/truncate the scientific input merely to meet a guessed runtime.

GPU-hour estimates exclude baseline answer generation. Development estimates are elapsed focused project weeks, not guaranteed full-time schedules; annotation adds human work. Avoid dollar estimates until the rental hardware and rate are selected.

## 3. Additional directions

The new candidates are **D–L: nine directions**. A, B and C retain their identities from the previous report.

### D. Does IC support useful selective prediction at honest operating points?

**Question and falsifiable hypothesis.** After a threshold is calibrated independently, does IC retain more queries than top-right P(YES) at a target accepted-answer error rate? Working hypothesis: IC provides at least **five percentage points more coverage at risk ≤ 0.30** on the initial Phi–TriviaQA setting. Failure to meet that margin, or a clear advantage for top-right, is informative. The target and margin are project design choices, not published results.

**Established / unanswered.** The original paper motivates abstention but Table 1’s AUROC and the released PRR implementation do not establish a deployable selective policy. Risk–coverage, selective QA under shift and risk certification are established: see [Ding et al.](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w1/Ding_Revisiting_the_Evaluation_of_Uncertainty_Estimation_and_Its_Application_to_CVPRW_2020_paper.pdf), [Kamath, Jia & Liang, ACL 2020](https://aclanthology.org/2020.acl-main.503/), and [Learn Then Test](https://arxiv.org/pdf/2110.01052). The unresolved method-specific issue is how much useful, independently validated coverage these three IC-related scores offer at explicit error budgets.

**Smallest credible experiment.** One model/dataset; the three frozen scores; a reference set to define thresholds, a labeled calibration set and a sealed test set. Report conditional risk at fixed coverage, full risk–coverage curves and coverage at independently calibrated thresholds. Add simultaneous binomial upper bounds; the precise fallback protocol is in Section 6. This is more than recomputing PRR.

**Resources/time.** Cached Phi–TriviaQA outputs; CPU analysis; **0 additional GPU hours**, approximately **2–3 weeks**. No extra model or dataset is essential.

**Confounders and novelty risk.** Sparse high-confidence tails, tied scores, label errors, threshold-selection leakage and query dependence. Base accuracy is identical across the three scores, so criticisms of AUROC based on comparing different classifiers do not directly apply. The novelty risk is **high** for a metric-only study and remains substantial for certification, which prior LLM work already explores.

**Meaningful negative result.** IC may have no operating-point advantage; no threshold may obtain a nonvacuous certificate; or a seemingly strong empirical curve may not survive independent threshold calibration. A vacuous bound can reflect limited calibration data or conservative statistics, not proof that the score is useless.

### E. Is IC stable under self-assessment wording and terminal formatting?

**Question and falsifiable hypothesis.** When the underlying answer prompt stays fixed, do equivalent self-assessment requests change IC’s rankings or accepted set? Hypothesis: a predefined wording/format change replaces at least **10% of the top-quartile accepted queries**, and IC is not consistently more stable than top-right P(YES). Evaluate rank changes separately from changes in score scale.

**Established / unanswered.** Appendix B supplies a template, not a systematic perturbation study. The broad issue has close precedents in [Mahaut et al.](https://aclanthology.org/2024.acl-long.250/), [ProSA](https://arxiv.org/abs/2410.12405), [Bakman et al.](https://aclanthology.org/2025.acl-long.1429.pdf) and [Kim & Kang](https://arxiv.org/html/2605.27752v1). The narrower unresolved issue is IC’s aggregation over a small suffix window, where serialization changes which token states receive weight.

**Smallest credible experiment.** Phi + 2,000–3,000 TriviaQA queries; a **2 wording × 2 terminal-format** design, selected before observing scores. Keep the same two few-shot examples, YES/NO verbalizers and answerability meaning. Preserve the chat template. Compare the author-style last-three-token policy with a predefined common post-question anchor as a diagnostic. Explicitly audit what every retained token can attend to. This must test valid windows, not compare a broken extractor against a repaired one.

Use AUROC differences, accepted-set overlap and a threshold fitted on the original template then frozen on alternatives. Wording, tokenization and length cannot be made perfectly orthogonal; document these residual differences. A score translation that changes a frozen threshold’s coverage is different from ranking failure.

**Resources/time.** One Phi model; no new answer generations; four self-assessment passes per query, with the baseline reusable; allow **1–5 GPU hours**, **2–4 weeks**.

**Confounders and novelty risk.** A changed request can legitimately elicit a different judgment; semantic equivalence needs review. Few-shot order, truncation and chat-role changes can dominate. Novelty risk is **moderate-to-high** for the exact IC study and high for a generic prompt robustness claim.

**Meaningful negative result.** Stable decisions and tight uncertainty bounds would validate this measurement protocol. Instability would qualify portability of the fixed default, not prove the model lacks knowledge.

### F. Are IC conclusions robust to correctness-labeling procedures?

**Question and falsifiable hypothesis.** Does the relative performance of IC and top-right P(YES) depend materially on the correctness evaluator? Hypothesis: their AUROC difference changes sign or by at least **one percentage point** across predefined, defensible labels; adjudicated disagreements account for a substantial share of the change.

**Established / unanswered.** §4.1 uses ROUGE-L > 0.3 for factual QA; the examined release does not completely specify the original scoring pipeline. Saved records contain the query, a reference string, generated text and label. [Santilli et al.](https://arxiv.org/html/2504.13677v2) directly establish broad evaluator/UQ interactions; [Srey et al.](https://arxiv.org/html/2606.27679v1) also investigate annotation choices. Neither should be treated as proof of IC-specific evaluator sensitivity.

**Smallest credible experiment.** Keep scores and answer texts fixed. Compare the explicitly documented ROUGE-L procedure against normalized exact match with **all official TriviaQA aliases**. Blindly adjudicate 100–200 outputs, combining a random sample with oversampled evaluator disagreements; report sampling weights for population estimates. Use two reviewers where possible, retain ambiguous cases, and report agreement. A frozen LLM judge is optional and is another evaluator, not ground truth. Compare paired metric differences and accepted-answer error under human review; optionally bound conclusions over unresolved labels.

**Resources/time.** Existing Phi–TriviaQA answers plus official aliases; CPU, **0 GPU hours** unless an optional judge is used; **1–3 weeks** plus annotation and mentor availability.

**Confounders and novelty risk.** Aliases can be incomplete; ROUGE overlap can reward wrong long answers; judges can share model biases; selective annotation without weighting biases estimates. Do not optimize the ROUGE threshold for IC. Novelty risk is **high** because the broad phenomenon has a direct precedent; the useful contribution is an IC-specific robustness audit.

**Meaningful negative result.** Conclusions survive evaluator changes and unresolved-label bounds. Alternatively, the initial IC/P(YES) difference may be smaller than evaluator uncertainty, limiting any claim of superiority.

### G. Does normalization or layer-dependent scale change what IC aggregation measures?

**Question and falsifiable hypothesis.** With hidden states and labels fixed, do normalization-aware readouts materially change IC discrimination and selective decisions? Working hypothesis: full final-RMSNorm readout at intermediate states changes held-out IC AUROC by at least **one percentage point**, in either direction, relative to the raw readout. A rank-preserving temperature control tests whether aggregation can change even when individual-cell discrimination does not.

**Verified implementation basis.** The author code applies `lm_head` directly to each returned hidden-state entry. In the inspected [Transformers v4.49.0 Phi implementation](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/phi3/modeling_phi3.py#L620-L662), intermediate entries are residual states before the final RMSNorm, while the last returned entry has already passed through that norm. The [norm implementation](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/phi3/modeling_phi3.py#L230-L244) includes both RMS division and learned channel weights. This verifies a relevant implementation distinction; it does **not** recover the unpinned software used for the published experiments. Confirm the same behavior in the actual reproduction environment.

**Established / unanswered.** Normalized logit lenses, representation drift and layer-dependent calibration are already studied by [Belrose et al.](https://arxiv.org/html/2303.08112v6), [Joshi et al.](https://arxiv.org/html/2511.00280v1) and [HyperLens](https://arxiv.org/html/2605.05741v1). The original IC analysis does not isolate raw scale, scalar normalization and learned channel gains under the same hidden states. Whether its fixed aggregation and apparent layer usefulness are robust to those choices remains a plausible method-specific research gap.

**Smallest credible experiment.** Phi + 3,000 TriviaQA queries, four predefined readouts from the same states: raw, scalar RMS-only, full final RMSNorm, and positive layer-wise temperature scaling. Keep α = 1, the final center and the same three token positions. Evaluate naive averaging as a secondary aggregation and top-right as an unchanged control. Section 5 specifies the complete primary experiment.

**Resources/time.** One Phi forward pass per query can supply every readout. Existing probability grids alone cannot recover state norms or normalized projections, so allow **1–4 additional GPU hours** if the reproduction did not cache them; **3–4 weeks** including analysis/write-up. Cache compact margins/norms rather than all full-sequence hidden states.

**Confounders and novelty risk.** RMS division is query-dependent, so it can change individual-cell ranks; learned channel weights also change projection direction. Neither is merely a constant temperature. Precision, already-normalized final states and representation drift need explicit controls. Normalization is not automatically a correction or a more truthful readout. Novelty risk is **moderate-to-high**, but the controlled IC-specific question is more focused than another generic confidence-depth study.

**Meaningful negative result.** Tight bounds show that the final-center IC result is robust despite large scale differences. Alternatively, naive averages may be fragile while default IC remains stable, supporting locality as protection from readout variation. A large change only shows dependence on the measurement choice; it does not prove the original estimator invalid or establish a causal account of knowledge.

### H. Does low IC predict the benefit of retrieval, rather than just failure?

**Question and falsifiable hypothesis.** At matched retrieval usage, does a low-IC router capture more net correction benefit than a question-only router or random routing? Hypothesis: its advantage over random is small once retrieval-neutral and retrieval-harmful cases are included, despite useful greedy-correctness discrimination.

Define paired outcomes `Y₀` without retrieval and `Y₁` with a fixed retrieval procedure. The utility target is `Δ = Y₁ − Y₀ ∈ {−1, 0, 1}`. Low `P(Y₀=1 | x)` is not generally the same ordering as high `E[Δ | x]`. Under a cost penalty, the generic decision rule compares expected benefit to cost; this is standard decision theory, not a new equation.

**Established / unanswered.** Figure 6 already tests IC routing. [Qian et al.](https://arxiv.org/html/2607.24010v1) directly study utility, harm and calibrated budgets; [Beyond Self-Knowledge](https://arxiv.org/html/2607.25600v1) studies uncertainty versus retrieval usefulness. [MICE for CATs, Subramani et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.615.pdf) also connects internal confidence to tool-use utility, with a learned estimator. The remaining opportunity is whether **this generation-free, training-free IC signal** supplies useful marginal routing information at its lower pre-decision cost. A text search not finding “Internal Confidence” in one paper is not proof that no equivalent method was tested elsewhere.

**Smallest credible experiment.** First use released paired direct/RAG outputs for exploratory analysis. Compare IC, top-right, random, always/never retrieve and a small question-only utility predictor on disjoint training/calibration/test partitions. Show benefit, harm and net gain at the same realized retrieval rates. A label-based oracle is only an offline upper bound. Rescue prediction within direct-answer failures is diagnostic, not a deployable policy that magically knows `Y₀`.

For fresh confirmation, use about 1,000 TriviaQA queries and one frozen evidence source/retrieval configuration. Record the retrieved passages and both answers. Do not reproduce an undocumented RAG pipeline by inference from its outputs.

**Resources/time.** Cached exploratory analysis: CPU, **0 GPU hours**. Fresh paired answers/retrieval: allow **2–10 GPU hours**, **3–5 weeks**; evidence preprocessing can dominate. Additional reasoning policies are a later alternative, not a second mandatory experiment.

**Confounders and novelty risk.** Retrieval quality, answer-length/evaluator effects, context leakage, pre-decision generation cost, and threshold budget mismatch. Novelty risk is **high**, especially given the July 2026 papers. This has high application value but is less safe than G for a short capstone.

**Meaningful negative result.** IC predicts errors but not which errors retrieval repairs; or the cheap signal matches a more expensive router at comparable total cost. Neither result follows from AUROC alone.

### I. Does greedy answerability represent reliability under another decoding policy?

**Question and falsifiable hypothesis.** Does IC rank the probability of correctness under a fixed stochastic decoding policy, or mainly the single greedy outcome? Hypothesis: a predefined subset has high sampled correctness despite greedy failure, and IC ranks this subset differently from consistently incorrect queries.

**Established / unanswered.** The paper explicitly chooses a greedy proxy, so finding it differs from sampling is not a refutation. [Kadavath et al., 2022](https://arxiv.org/html/2207.05221v4) distinguish types of self-evaluation; [Song et al., 2024](https://arxiv.org/abs/2407.10457) examine nondeterminism in evaluation. The recent [knowledge-accessibility study, October 2026](https://arxiv.org/html/2610.03052v1) also studies sampling stability. IC-specific behavior across these targets is not established by the sources examined.

**Smallest credible experiment.** Phi + 500 randomly selected TriviaQA queries; greedy answer plus **five independent samples** at one frozen temperature/top-p policy. Compare IC with sampled correctness fraction using binomial uncertainty, proper-score diagnostics and descriptive subgroup comparisons. Do not treat five samples as exact latent reliability or select examples after seeing their disagreement.

**Resources/time.** One model/dataset; 2,500 additional short answers; allow **2–8 GPU hours**, **3–4 weeks**.

**Confounders and novelty risk.** Sampling noise, evaluator bias, decode-length changes and hardware nondeterminism; the target changes with the policy. Novelty risk is **high** for the broad question and moderate-to-high for IC-specific target mismatch.

**Meaningful negative result.** IC agrees with both reliability notions within estimable precision, supporting the greedy proxy in this setting. A weak result with five noisy labels per query is inconclusive rather than evidence of equivalence.

### J. Do readout precision and probability saturation affect IC conclusions?

**Question and falsifiable hypothesis.** Holding the backbone states fixed, does reduced-precision readout create ties or saturation that alter IC comparisons? Hypothesis: a measurable part of an apparent sub-percentage-point method difference disappears under stable float32 readout.

**Established / unanswered.** Numerical precision and monotone-score ties are standard issues. The original release does not supply a complete experimental precision protocol. This is distinct from quantizing the model: only projection/softmax/storage changes. Whether the effect is scientifically material for these IC results is unverified.

**Smallest credible experiment.** On the same Phi states, compare the original readout dtype with float32 projection and binary softmax, preserving the model’s forward precision. Record margins before sigmoid, exact ties, saturation and paired ranking/operating-point changes. Rounded/saturated saved probabilities cannot be inverted to recover their original margins reliably. This fits naturally as a control in G.

**Mathematical angle.** For a monotone rounding map, only pairs collapsed to ties can change AUROC; the magnitude is bounded by half the fraction of opposite-class pairs that newly collide. For fixed nonnegative normalized IC weights, per-cell errors bounded by ε imply aggregate error ≤ ε; only score pairs within 2ε can reverse. These are elementary bounds, not proposed novel theorems.

**Resources/time.** Phi + the same 2,000–3,000 questions; **0 extra forward passes** if measured during G, otherwise allow **0–2 GPU hours**; **1–2 weeks**. No additional model/dataset.

**Confounders and novelty risk.** Float32 readout from low-precision states is not a float32 model. Disabling other accelerations can inadvertently change states. Novelty risk is **high** and this becomes an engineering check if no material effect is quantified.

**Meaningful negative result.** An explicit bound and observed tie rate show precision cannot explain the comparative result. This is useful support for G, but probably too small for the entire capstone.

### K. Does weight quantization preserve uncertainty decisions?

**Question and falsifiable hypothesis.** Does one practical 4-bit Phi variant preserve IC-based acceptance decisions even when overall answer accuracy changes little? Hypothesis: a threshold calibrated on the original model fails to retain its risk/coverage behavior after quantization, beyond what overall accuracy change explains.

**Established / unanswered.** The broad phenomenon is already studied in [When Quantization Affects Confidence…, NAACL Findings 2024](https://aclanthology.org/2024.findings-naacl.124/), [Quantized Can Still Be Calibrated, ACL 2025](https://aclanthology.org/2025.acl-long.1473/) and [Target-Aware Calibration Data Selection…, August 2026 preprint](https://arxiv.org/abs/2608.21019). An IC-specific layer-aggregation comparison is a narrower possible gap, not a new quantization-calibration problem.

**Smallest credible experiment.** Phi + 2,000 TriviaQA queries; original precision versus **one fixed quantization scheme**, each with its own greedy labels. Compare frozen-threshold transport and separately recalibrated thresholds. Also analyze common-label scoring as an explicitly different diagnostic; do not mix correctness targets across model variants.

**Resources/time.** One model family in two weight representations; fresh answers and forward passes; allow **1–5 additional GPU hours**, **2–4 weeks**. A 16–24 GB GPU can run the original baseline; quantization is not essential to make this initial project feasible.

**Confounders and novelty risk.** Backend/kernel changes, model revisions, tokenization and altered correct/incorrect base rates. Novelty risk is **high**; a single quantization setting with no interpretive analysis is a benchmark check, not a strong contribution.

**Meaningful negative result.** Ranking survives but operating thresholds do not, or both survive with tight bounds. Either conclusion must be limited to the selected quantization procedure.

### L. Which failure types escape query-level confidence?

**Question and falsifiable hypothesis.** At comparable question complexity, does IC treat confidently wrong factual answers differently from evaluator/alias disagreements or reasoning failures? Hypothesis: confidently wrong factual responses are disproportionately represented among high-IC errors after matching simple query characteristics.

**Established / unanswered.** The original paper spans tasks but does not supply a fine-grained error taxonomy. [Semantic Entropy Probes, Kossen et al., 2024](https://arxiv.org/html/2406.15927v1) target confabulation and discuss shortcuts; [Masked by Consensus, ACL 2026](https://aclanthology.org/2026.acl-long.483.pdf) finds task-dependent self/peer behavior; [Two Axes of LLM Abstention](https://arxiv.org/html/2607.08456v1) explicitly distinguishes correctness from question answerability. Generic “different errors need different uncertainty” is therefore not new.

**Smallest credible experiment.** Begin with 200–300 blinded Phi–TriviaQA outputs, sampled across score strata and correctness outcomes. Predefine a small annotation rubric, including ambiguous/unsupported cases; use reviewer agreement and weighted population estimates. Match on length, question form and entity familiarity where observable. Report confident-error rates by type. An AUROC calculated within a subgroup containing only errors is undefined and should not be reported. A cross-task SciQ/GSM8K addition is optional only after enough examples support one predeclared contrast.

**Resources/time.** Cached answers; CPU and annotation; **0 GPU hours** initially, **2–4 weeks**. Any second-task generation needs a separate allowance.

**Confounders and novelty risk.** Taxonomy subjectivity, tiny subgroups, post-hoc storytelling and unobserved difficulty. An answer’s wording cannot establish its internal causal failure mechanism. Novelty risk is **high** unless a focused hypothesis and controlled contrast replace a gallery of interesting examples.

**Meaningful negative result.** No subtype separation within useful confidence bounds, or apparent differences vanish after simple matching. This is a good supporting analysis, less compelling as the sole project.

## 4. Ranking against A and B

These are ordinal judgments for **your initial model/dataset, 3–5 week window and limited compute**. “Originality” refers to a potential narrow contribution, not an established novelty claim. “Risk” combines overlap, implementation burden and the chance of an uninterpretable result; a clean negative result is not itself high risk.

The nearest precedents for **B** deserve explicit weight: [Seo, Lee & Yeo, Quantifying Genuine Awareness (version revised March 2026)](https://arxiv.org/html/2509.15339v2) study question-side shortcuts; [Xiao et al., Generalized Correctness Models (2025)](https://arxiv.org/html/2509.24988v1) compare self and external correctness prediction; [Ashuach et al., Masked by Consensus (ACL 2026)](https://aclanthology.org/2026.acl-long.483.pdf) use controlled self/peer and disagreement evaluations. These do not settle frozen IC’s behavior, but they substantially narrow B’s possible originality. For **A**, the closest precedent is the original paper’s own Appendix D.3–D.5: its remaining opportunity is selection stability and held-out generalization, not establishing that centers vary.

| Rank | Candidate | Scientific value | Potential originality | Feasibility | Main risk / overall risk |
|---|---|---|---|---|---|
| **1** | **G: normalization/scale-controlled IC analysis** | High: tests interpretation of the actual computation | Moderate; normalized lenses and layer calibration already exist | High after baseline; one extraction pass | May reduce to known readout sensitivity; **moderate** |
| **2** | **E: self-assessment wording × suffix formatting** | High: tests stability of the measurement protocol | Moderate-to-low; precise IC window controls are the opportunity | High; a few forward passes, no new answers | Tokenization/semantic changes complicate interpretation; **moderate** |
| **3** | **D: selective operating points + honest risk calibration** | High practical value | Low-to-moderate; theory and broad evaluation are established | **Very high; CPU-only with cached outputs** | Certificates may be vacuous; metric-only result is weak; **low-to-moderate** |
| **4** | **H: IC versus marginal retrieval benefit** | Very high application value | Low-to-moderate; direct 2026 precedents | Medium; cached exploration easy, fresh RAG harder | Pipeline confounds and substantial overlap; **high** |
| **5** | **Existing B: information beyond question-only difficulty** | High interpretive value | Moderate-to-low; close self/peer and shortcut precedents | Medium; initial CPU controls easy, stronger second-model test harder | Overclaiming model-specific self-knowledge; **moderate-to-high** |
| **6** | **F: correctness-label sensitivity** | High validity value | Low-to-moderate; close evaluator-bias literature | High, conditional on annotation | Labeling ambiguity and weak method differences; **moderate** |
| **7** | **Existing A: selection stability / held-out center-locality value** | Moderate-to-high | Low-to-moderate; original supplement already tunes centers | Very high on cached grids | Ordinary sweep mistaken for research; **moderate** |
| **8** | **I: greedy proxy versus sampled reliability** | Moderate-to-high | Low-to-moderate | Medium; repeated answer generation | Noisy reliability estimates and changed target; **moderate-to-high** |
| **9** | **L: controlled failure-type analysis** | Moderate-to-high | Low-to-moderate | Medium-to-high; annotation is bottleneck | Post-hoc taxonomy / insufficient subgroup size; **moderate-to-high** |
| **10** | **J: precision/saturation analysis** | Moderate as a control | Low unless effect is substantial | Very high when combined with G | Engineering-only contribution; **high as standalone** |
| **11** | **K: weight-quantization preservation** | Moderate practical value | Low; heavily studied broadly | Medium-to-high | Backend confounds and narrow benchmark value; **high** |
| **12** | **Existing C: alternative aggregation kernel** | Low-to-moderate without motivating evidence | Low | High implementation feasibility | Arbitrary formula / parameter sweep; **high** |

**Why G beats B here:** the model and answer outcomes can stay fixed, and the competing explanations have explicit computational controls. B’s one-model question-only comparison is useful but cannot by itself establish model-specific knowledge; its stronger second-model disagreement study increases scope. G still needs a scientific result beyond “normalization changes numbers.”

**Why D is the fallback despite E ranking second:** a fallback should remain deliverable if GPU extraction or a richer analysis stalls. D operates on the baseline cache and has a complete statistical workflow. E is an attractive alternative primary project, but it needs new model passes and careful prompt engineering, so it is less independent of the primary’s bottlenecks.

**Why H is not first:** it asks the most direct resource-allocation question, but the original Figure 6 and July 2026 utility-routing papers reduce broad novelty, while a reproducible fresh RAG system consumes the short project window. It becomes attractive if the mentor values applied evaluation and accepts the narrower low-cost-IC contribution.

## 5. Clearly defined primary experiment: G

### Working title and intended claim

**“How readout normalization and layer scale affect Internal Confidence.”**

Permissible conclusion: within a pinned Phi–TriviaQA protocol, specified IC conclusions are stable or sensitive to specified readout choices, with quantitative bounds and controls. Impermissible conclusion: normalization recovers “true knowledge,” proves a layer contains epistemic uncertainty, or produces a generally superior new estimator.

### Mathematical basis

For Phi’s bias-free head, let `a = WYES − WNO` and let `h` be the retained hidden state. The binary softmax in Eq. (1) is

\[
d(h)=a^\top h,\qquad P(\mathrm{YES}\mid h)=\sigma(d(h)).
\]

For a raw intermediate residual, define

\[
r(h)=\sqrt{\frac{1}{D}\sum_{j=1}^{D}h_j^2+\epsilon},\qquad
\operatorname{RMSNorm}(h)=\gamma\odot h/r(h).
\]

The full normalized margin is `aᵀ(γ ⊙ h)/r(h)`. Two distinctions matter:

1. Dividing by a **query-dependent** RMS can change query ranks within one cell.
2. Applying learned channel weights γ can change the readout direction; it is not just a scalar temperature.

In contrast, for a fixed positive layer temperature `Tₗ`, replacing `σ(dₙ⁽ˡ⁾)` by `σ(dₙ⁽ˡ⁾/Tₗ)` preserves each cell’s query ordering and AUROC in exact arithmetic. Nevertheless,

\[
\sum_{l,n}w_n^{(l)}\sigma(d_n^{(l)}/T_l)
\]

need not preserve the ordering of the original weighted average. Thus aggregation sensitivity can occur without any improvement or degradation in individual-cell discrimination. This follows from standard monotone transformations and nonlinear aggregation; it is **not a new mathematical theorem**. IC has no inherent requirement to be invariant to these transformations. The scientific issue is the empirical consequence for the interpretation and use of its readout.

### Fixed design

| Item | Predeclared choice |
|---|---|
| Backbone | Phi-3-mini-4k-instruct; pin weights, tokenizer, chat template and library implementation |
| Dataset | 3,000 fresh, deduplicated TriviaQA queries not used to debug reproduction; retain official aliases and pin the dataset configuration/source split |
| Partitions | 500 reference queries for **unlabeled** scale estimates; 500 development queries for checks and precision/power planning; 2,000 sealed test queries |
| Answer target | One frozen greedy-generation protocol and one fully specified correctness procedure; reuse answers/labels for all readouts |
| Self-assessment | Frozen baseline prompt and two examples; same YES/NO token IDs and same last-three-token positions |
| Aggregation | Original final-layer/final-token center, α = 1; no label-driven center or bandwidth selection |
| Primary comparison | Full-RMSNorm IC minus raw-readout IC on test AUROC; report the paired difference and 95% interval, in percentage points |
| Practical margin | One AUROC percentage point; not a guarantee that the chosen sample size resolves such a difference |
| Secondary outcomes | Risk among the top 25% by score; accepted-set churn; rank correlation; cell AUROC, margin scales and saturation; naive averaging and unchanged top-right controls |

The primary hypothesis is a **material change**, not necessarily an improvement. Prefer the raw/full-norm contrast selected here rather than choosing the most favorable variant after seeing test outcomes. If uncertainty is too wide, report that honestly; increasing sample size must follow a development-stage precision rule, not the sign of test results.

Here “fresh” means prospectively reserved for this study, not unknown to the pretrained model. Ideally reserve this cohort before inspecting baseline reproduction results. If the examined author cohort exhausts the intended source split, explicitly choose and document a new cohort; do not quietly substitute a different split and claim a direct replication of Table 1. If no untouched cohort is feasible, retain the analysis as exploratory and weaken the inferential claim.

### Four readouts, all from the same forward states

| Readout | Definition | Role |
|---|---|---|
| **R0: raw** | Reproduce direct head projection of each returned entry | Baseline computational definition |
| **R1: scalar RMS-only** | On nonfinal entries, project `h/r(h)` | Isolate query-dependent magnitude normalization without learned channel gains |
| **R2: full final RMSNorm** | On nonfinal entries, apply the model’s existing final RMSNorm then project | Standard normalization-aware lens; **primary contrast with R0** |
| **R3: layer-temperature control** | On nonfinal entries, divide raw margins by one fixed positive `Tₗ` | Isolate aggregate sensitivity while preserving individual-cell ranks |

**Leave the final returned entry unchanged in every variant.** It is already normalized in the inspected implementation. Do not normalize it twice. Retain the same grid convention, including the embedding entry if the reproduced author grid includes it, and label that entry correctly. Top-right P(YES) should therefore be identical across R0–R3; disagreement is a diagnostic failure to resolve before analysis.

For R3, predefine `sₗ = sqrt(mean(d²))` over the 500 reference queries and the retained token positions. Set `Tₗ = max(sₗ, 10⁻⁶)/max(sL, 10⁻⁶)` and `TL = 1`. Do not search temperatures or optimize them against labels. This is a **label-free, data-adaptive diagnostic**, not a new calibration method or a strictly data-free estimator.

Use a common stable float32 projection/sigmoid calculation from the fixed backbone states for the scientific R0–R3 comparison. Separately retain the original-dtype readout as a reproduction/precision check. These operations do not turn the backbone into a float32 model. No learned translators or fine-tuning are necessary.

### Analysis and interpretation

1. Verify R0 against the baseline cache and verify final-cell invariance. Store margins before sigmoid, RMS values and normalized margins; saved P(YES) alone is insufficient.
2. Produce the primary paired AUROC interval with a predeclared bootstrap procedure, preferably resampling query groups where relevant. Keep all explanatory comparisons clearly secondary; use multiplicity adjustment if making several confirmatory claims.
3. At top-quartile coverage, report retained error and `1 − |A₀ ∩ A₂|/k` for accepted sets of equal size k. Resolve score ties without labels. This is a batch ranking diagnostic, **not** a deployable threshold calibrated without test inputs.
4. Inspect whether R3 changes aggregate decisions while cell rankings stay fixed. Distinguish that from R1/R2 changes in individual-cell discrimination. Display scale and cell-AUROC curves together; do not infer information from raw score magnitude alone.
5. Interpret outcomes proportionally: a normalization gain supports a readout alternative in this setting; a loss shows the raw readout may contain useful information; stability supports robustness. None identifies a uniquely correct intermediate representation.

**Stopping rule for scope:** complete this one-model, one-dataset study before adding tasks. If time remains, a frozen Phi–SciQ follow-up can test transfer, using newly complete outputs rather than treating the released 250-query post-split cohort as a large confirmation set. A second model is not required for the initial claim and should not delay the core report.

### Schedule and deliverable

| Week after reproduction | Deliverable |
|---|---|
| 1 | Freeze readout definitions/splits; verify hidden-state conventions; benchmark extraction; document mathematical controls |
| 2 | Extract all four readouts in shared passes; freeze analysis; retain a sealed test partition |
| 3 | Paired analysis, risk diagnostics, scale controls and uncertainty intervals |
| 4 | Write the result, limitations and reproducible protocol; optional small frozen transfer check only if core work is complete |
| 5, if available | Mentor-directed refinement and final presentation; no obligation to invent an additional method |

The deliverable is a documented controlled experiment, a small set of paired plots/tables and an account of what the evidence does and does not support. A few heatmaps or the best-performing normalization setting alone would not satisfy this plan.

## 6. Conservative fallback: D

### Question and metrics

For score `s(x)` and threshold t, define coverage and accepted-answer risk as

\[
C(t)=\Pr\{s(X)\geq t\},\qquad
R(t)=\Pr\{Y=0\mid s(X)\geq t\}.
\]

If no queries are accepted, empirical conditional risk is undefined; report zero coverage rather than claiming perfect reliability.

Report empirical risk–coverage curves, selected operating points and AURC as a descriptive summary. With descending confidence ranks and errors `eᵢ`, the discrete convention is

\[
\operatorname{AURC}=\frac1N\sum_{k=1}^{N}\frac{\sum_{i=1}^{k}e_i}{k}
=\frac1N\sum_{i=1}^{N}e_i(H_N-H_{i-1}).
\]

This displays the strong weight given to early confident errors. For illustration, with six cases and two errors, error ranks `{1,6}` and `{3,4}` both yield AUROC 0.5, but AURC is respectively **157/360** and **94/360** under this convention. This is an analytic example, not an experiment or a new result.

Do not argue that AURC is universally superior. [Traub et al.](https://arxiv.org/html/2407.01032v2) explain its shortcomings. Their AUGRC is an affine function of AUROC at fixed accuracy, so simply adding AUGRC here would not supply independent ranking evidence. [Ding et al.](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w1/Ding_Revisiting_the_Evaluation_of_Uncertainty_Estimation_and_Its_Application_to_CVPRW_2020_paper.pdf) also show why **full** ROC dominance at equal accuracy corresponds to risk–coverage dominance. The useful extra evidence is at explicit operating points and under independent threshold selection.

### Small, fully specified protocol

Use the three reproduced, frozen confidence scores; no center tuning. Prefer at least **3,000 baseline queries**, partitioned into 500 reference, 1,000 calibration and 1,500 sealed test queries. If only released records are available, label the result exploratory and retain that limitation.

1. Independently of the calibration records, use reference-score quantiles to fix five thresholds per method, corresponding approximately to coverage `{0.10, 0.25, 0.50, 0.75, 1.00}`. Include the all-accept threshold explicitly. Accept tied scores as a whole; realized coverage can differ from nominal coverage.
2. On calibration data, count accepted examples n and errors k for each fixed candidate. Compute a one-sided Clopper–Pearson upper bound U with failure probability **0.05/15**, covering all three methods × five thresholds simultaneously. Set U = 1 if n = 0.
3. For each method, choose the largest-calibration-coverage candidate satisfying **U ≤ 0.30**. If none qualifies, report that no nonzero-coverage candidate was certified. A predefined 0.20 risk target may be a secondary stress test using the same simultaneous upper bounds; it does not require another error budget when the candidate policies are unchanged. Adding more candidate policies does require updating the simultaneous family.
4. Apply the selected thresholds unchanged on the sealed test set. Report realized coverage, accepted error, sample counts and intervals, alongside the ranking-only curves. Compare IC with top-right, not just with random ordering.

This instantiates established [Learn Then Test](https://arxiv.org/pdf/2110.01052) reasoning. With fixed candidate policies and independent identically distributed calibration draws, simultaneous binomial bounds allow data-dependent selection among certified candidates while controlling **population conditional error** with probability at least 0.95 over calibration sampling. It is not a guarantee that every finite test sample has error ≤ 0.30, nor a guarantee under distribution shift or incorrect labels. Query dependence requires deduplication/independence justification; cluster-bootstrap intervals alone do not restore the binomial guarantee. If independence cannot reasonably be defended, retain an empirical analysis and withdraw the formal certificate claim.

Test-set intervals conditional on the selected thresholds describe those deployed policies. They do not measure how much threshold selection would vary across new calibration samples; any repeated-split analysis of that variation is a separate, clearly labeled analysis.

The thresholding procedure uses labels, even though the underlying IC score is training-free. Raw IC values need not be calibrated correctness probabilities for this procedure to be valid.

**Fallback success:** establish whether IC offers additional independently validated coverage, and separate ranking performance from calibration-data cost. A meaningful null is that top-right matches/exceeds IC with sufficiently narrow uncertainty. A vacuous certificate is also reportable, but explain whether accepted sample size or estimated error makes certification fail. This is a conservative capstone evaluation, not an original selective-prediction theory.

## 7. Decision to discuss with the mentor

The key decision is **what kind of contribution counts for this capstone**:

> May I make the primary contribution a controlled mathematical and empirical analysis of IC’s readout assumptions, with a bounded negative result acceptable, rather than inventing a new confidence estimator?

Propose **G as primary**, one pinned Phi–TriviaQA experiment, 3,000 queries, approximately one additional extraction pass and four weeks after reproduction. Request agreement on the practical-effect margin, acceptable precision and whether a second task is necessary for the final submission. Do not promise publishable novelty or select a “winning” normalization before the evidence exists.

Agree in advance that **D is the conservative fallback** if state extraction proves unreliable or the mentor prefers an operational evaluation. Its contribution is actual selective performance with honest calibration, not a PRR implementation repair. If the mentor instead prioritizes an applied routing contribution and accepts substantial prior overlap, choose H deliberately and budget the fresh paired RAG experiment; do not silently add it to G.

The previous B and A remain reserve options. None should be expanded merely because a negative result seems less exciting. The project should finish with one coherent question, controls that make its answer interpretable, and claims no broader than the evidence.
