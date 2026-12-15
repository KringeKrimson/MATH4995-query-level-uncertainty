# Phase 3.3 — held-out Extension G results

24 October 2026, Hong Kong. **PASS: the fixed 2,000-query experiment, encrypted-capture integrity, complete local scientific audit and independent statistical replay.** No favorable effect was required for this status. [Actual private Kaggle saved version 361691382](https://www.kaggle.com/code/sushobhanrai/math4995-g-test2000-recovery-v1-1?scriptVersionId=361691382), recovery notebook version1. The 500-reference and 500-development runs were preserved and not rerun.

## Abstract

We tested sensitivity of Internal Confidence (IC) to intermediate readout normalization and scale using one pinned Phi-3-mini-4k-instruct backbone and 2,000 prospectively held-out TriviaQA train-source queries. Four readouts shared answers, lexical correctness labels, selected states and aggregation; the already-normalized final returned state remained unchanged. The pre-specified full-RMSNorm minus raw weighted-IC AUROC difference was **+0.001743**, with paired stratified bootstrap 95% interval **[−0.005644,+0.009007]**, wholly inside the predefined ±0.01 practical margin. Nevertheless, R0/R2 accepted-set churn at 25% coverage was **13.2%**. Positive layer-temperature scaling preserved all cell margin AUROCs but changed aggregate rankings. These results support practically small normalization sensitivity of weighted AUROC in this setting, alongside sensitivity of score levels, intermediate diagnostics and selected answers. Conclusions concern the frozen reconstructed lexical target and inference protocol.

## Experimental definition and approved operational amendment

The [methods/provenance appendix](METHODS_AND_PROVENANCE.md) gives exact prompts, model configuration, source/split reservation, mathematical definitions, analysis and checksums. Primary G remains the October 14 controlled normalization/scale question; D and E were not implemented or evaluated here.

Exactly the reserved **2,000 sealed-test IDs**, no substitution, omission or expansion; 940 lexical positives and 1,060 negatives. Official TriviaQA train source, pinned revision/configuration, frozen exclusion/deduplication graph and disjoint 500/500/2,000 partitions. This is a prospective controlled experiment rather than direct Table1 reproduction. Phi revision `f39ac1d28e925b323eae81227eaba4464caced4e`, FP16/eager, one visible T4 GPU0; greedy128, fixed examples/EOS and full-answer evaluation. Reference-position reconstruction retains three final positions and 33 returned entries, including embeddings. Concrete historical examples and the complete historical scoring environment remain unavailable.

R0 is raw projection; R1 scalar RMS-only; R2 RMS division plus pretrained final gamma; R3 immutable positive temperatures fitted from **500 unlabeled reference queries**. All scientific projections/sigmoids are common CPU float32 from fixed FP16 states/head weights; aggregation float64. Original GPU FP16 readout remains a separate precision diagnostic. The final returned state is never normalized again. One answer, label and cache serve all variants. No temperatures, prompts, evaluator, precision, centers, locality or sample size were tuned after test outcomes.

The original saved version 361687544 failed **before model allocation or inference**: Python `splitlines()` split four literal U+0085 characters inside one valid JSON string. The user explicitly approved a one-line physical-newline reader correction, transparent lock/notebook revision and one recovery submission. All input bytes, questions, prompt/token plans and scientific/statistical definitions were preserved; AST comparison verifies every other function unchanged and 24 other locked files retain their hashes. Original lock is preserved. [Failure evidence](FAILED_ATTEMPT_v1.md), [amendment validation](ingestion_amendment_v1.1/validation.json). There was **one actual pretrained test experiment**, following one failed setup/ingestion job; no outcome-seeking rerun.

## Primary confirmatory result

**AUROC(R2 IC)−AUROC(R0 IC) = +0.001743275793.** The locked 10,000-replicate paired, correctness-class-stratified query percentile bootstrap, NumPy PCG64 seed 4995, gives **95% CI [−0.005643541750,+0.009007426736]**. In AUROC percentage points: **+0.1743 pp [−0.5644,+0.9007 pp]**.

The interval is wholly within **[−0.01,+0.01]** and excludes neither zero nor either direction of a small effect. It therefore supports a **practically small AUROC difference under the pre-specified criterion**. This conclusion follows from containment within the practical bounds, not from containing zero. It does not establish an exactly zero effect, global equivalence of the readouts, semantic-correctness robustness or unchanged decisions. The upper endpoint remains close to the +0.01 bound; uncertainty is retained rather than increasing the sample or changing the margin.

Independent pairwise AUROC and pair-matrix/class-count bootstrap replay reproduced the estimate and interval within 1e−12 (largest interval endpoint discrepancy about 7e−17). Both use the same predeclared random draws, independently implemented calculations. The interval conditions on observed correctness class counts and adequate query independence.

![Primary paired effect](figures/primary_paired_effect.png)

## Main results and fixed controls

All AUROCs below use the same canonical-reference ROUGE-L F1>0.3 target. Only R2−R0 weighted IC is confirmatory; other comparisons are descriptive. Accuracy is shared across variants: **940/2,000 = 47.0%**.

| Scientific readout | Weighted IC AUROC | Naive-average AUROC | Shared top-right AUROC |
|---|---:|---:|---:|
| R0 | 0.637533 | 0.647471 | 0.634029 |
| R1 | 0.642382 | 0.642329 | 0.634029 |
| R2 | 0.639276 | 0.605520 | 0.634029 |
| R3 | 0.642698 | 0.647529 | 0.634029 |

Original FP16 IC AUROC is **0.637465**; original FP16 naive/top-right are **0.647433/0.633912**. These precision diagnostics are separate from the scientific float32 comparison. Four scientific final rows/margins/top-right values are **bitwise identical for every query**. No readout is selected as a winner.

Mean IC shifts from R0 **0.458290** to R2 **0.580376** (R1 0.475188; R3 0.488391) while answers/accuracy remain fixed. Score levels are not evidence of improved calibration or greater semantic knowledge.

## Readout scale, individual cells and aggregation

**RMS and gamma change cell ordering.** R1 divides by each query/token state's own positive RMS, rather than one common layer constant; this can change between-query ordering. R2 additionally changes the channel weighting through pretrained gamma. Across the 97 nonconstant margin cells, R1/R2 correlations with R0 have medians **0.997955/0.994483** and minima **0.759711/0.753993**. R2 versus R1 has median **0.997632**, minimum **0.984426**, separating additional gamma effects from scalar RMS effects. Two embedding/suffix cells are constant and have undefined rank correlations; undefined cells are not treated as zero correlation. Cellwise probability-AUROC changes versus R0 range **−0.007902 to +0.036677** for R1 and **−0.014366 to +0.024642** for R2. These are descriptive grids, not independently tested discoveries.

**Positive layer scaling changes aggregation without new cell margin discrimination.** R3 has zero strict cell margin-order reversals, one float32 margin tie created, and all defined margin-rank correlations at least **0.999999999625**. All 99 margin-cell AUROCs remain exactly equal to R0. Nevertheless, aggregate R3 IC has **104,644 strict pair reversals** among 1,999,000 query pairs, Spearman **0.980369**, and **8.6%** accepted-set churn. A fixed positive scalar preserves cell ordering in exact arithmetic, but sigmoid transformations and summation across cells need not preserve aggregate ordering.

**Attenuation anchors the result to the common final row.** The unchanged final row carries **72.1335%** of layer weight; the unchanged top-right cell carries **52.0370%** of total weight. R2's naive-average AUROC decreases by **0.041951** (4.1951 pp), whereas weighted IC changes by +0.001743. This contrast and the contribution plots are consistent with damping of intermediate differences by the fixed final-centered weights. They are descriptive aggregation diagnostics, not a new confirmatory interaction test or proof that intermediate representations are invariant. Weak weighting can also limit what the aggregate reveals about large changes in early layers.

Across held-out queries/tokens, layer-margin RMS ranges are R0 **0.0762–25.9898**, R1 **0.7332–5.5646**, R2 **1.0696–10.6675**, R3 **1.3052–1.3790**. R3 scales are more uniform on test but were fitted only on reference data, not forced equal using test states. Full layer/token data appear in the aggregate CSVs.

![Scale and score diagnostics](figures/scale_score_auc.png)

## Rankings and accepted-answer selection

Top 25% selection uses exactly **k=500**, with the frozen label-free SHA256 tie rule. These batch-ranking diagnostics do not fit deployable thresholds or establish selective-risk certificates.

| Readout | Accepted lexical errors | Error among accepted | Overlap with R0 | Churn from R0 |
|---|---:|---:|---:|---:|
| R0 | 187/500 | 37.4% | 500 | 0.0% |
| R1 | 185/500 | 37.0% | 462 | 7.6% |
| R2 | 179/500 | 35.8% | 434 | 13.2% |
| R3 | 186/500 | 37.2% | 457 | 8.6% |

R0/R2 replaces **66 of500** accepted queries, despite practically small global AUROC change. R2 has eight fewer accepted lexical errors, a descriptive 1.6-point difference in accepted error without a new confirmatory claim. Aggregate R0/R2 Spearman is **0.957749**, with **159,367/1,999,000** strict pair reversals; R1 has Spearman0.986380 and 92,273 reversals. AUROC averages positive/negative pair ordering across the score range; changes can cancel globally or occur near the acceptance cutoff. Thus global discrimination stability can coexist with changed selections. High correlation alone does not establish policy invariance.

![Coverage and saturation](figures/coverage_and_saturation.png)

## Numerical saturation and ties

Among **198,000 probability cells per variant**, exact endpoint counts are:

| Readout | P(YES)=0 | P(YES)=1 |
|---|---:|---:|
| R0 | 5 | 7,729 |
| R1 | 0 | 64 |
| R2 | 0 | 1,255 |
| R3 | 0 | 0 |

R3 breaks **3,256,489** probability pair-cell ties and creates seven, with zero strict probability-order reversals. Its probability-cell AUROC changes range **−0.00009334 to +0.03655008**, despite unchanged margin-cell AUROCs. This reflects finite-precision sigmoid saturation/ties rather than new underlying cell discrimination. Pair-cell events are summed diagnostics across 99 cells, not millions of independent examples. One additional float32 margin tie does not alter any cell's AUROC here.

All scalar IC reconstructions differ by at most **2.22e−16**. Original saved FP16 logits→CPU probability replay maximum error **0.00024414**, within frozen0.001 tolerance. Scientific sigmoid error is at most **8.90e−8**. Maximum absolute margin errors versus independent float64 references: R0 **1.327e−4**, R1 **2.424e−5**, R2 **2.889e−5**, R3 **4.607e−7**; each passed its existing combined absolute/relative tolerance. These maxima alone are not replacements for the mixed-tolerance tests. Scientific R0 versus original FP16 per-query IC differs by at most **0.007584**, although their AUROCs are close. No numerical check was weakened.

## Evaluator and generation diagnostics

| Frozen evaluator | Lexical positives | Accuracy | Disagreements with primary | R0 / R2 IC AUROC |
|---|---:|---:|---:|---:|
| Canonical ROUGE-L>0.3, primary | 940 | 47.00% | — | 0.637533 / 0.639276 |
| Strict official-alias EM | 759 | 37.95% | 229 | 0.642864 / 0.647418 |
| Maximum-alias ROUGE-L>0.3 | 1,029 | 51.45% | 89 | 0.645130 / 0.647834 |

Of the 229 strict-alias disagreements, **205** are primary-only and **24** strict-only. All 89 maximum-alias disagreements are supplementary-only. Continuous maximum-alias token F1 mean is **0.472845**; it is not converted into a new binary target. Labels were recomputed and verified, never manually corrected. These differences show evaluator sensitivity; none of these automatic targets is established semantic truth. Prior bounded debugging/development reviews documented shared-word false positives, alias breadth and morphology/diacritic/verbosity mismatches; no semantic labels are imputed to these test disagreements without annotation.

Generation uses the unchanged full-answer 128-token rule: median **5**, mean **14.93**, 95th percentile **62**, maximum128 tokens. **28 responses (1.4%)** reach the cap; all are primary lexical negatives and remain included. The other 1,972 stop on a frozen EOS token. **228** answers exceed20 whitespace-separated words (four primary positives); **17** contain multiple lines. Word-count flags are descriptive and fixed from development. These observations show a remaining interaction between full-answer lexical scoring and generation behavior; they do not establish what uncapped or extracted answers would achieve. No retries, extraction or cap exclusions were introduced.

## Development comparison and scientific conclusion

Development500's exploratory R2−R0 effect was **−0.001324 [−0.015713,+0.012968]**; it was unresolved against the practical margin. The held-out effect is +0.001743 with a narrower interval wholly inside the margin. This is a descriptive comparison between independent reserved partitions, not a new test of partition differences. Baseline R0 AUROC is 0.637533 on test versus 0.662667 on development; primary lexical accuracy is47.0% versus 45.2%. No setting was adjusted to match development or the paper.

**The fixed IC aggregation is relatively robust in held-out lexical AUROC to this raw/full-RMSNorm contrast at the predefined one-point margin, but readout choice still changes score levels, cell interpretation, aggregate ordering and accepted sets.** Scalar RMS and gamma have distinguishable individual-cell effects; positive layer temperatures illustrate aggregate scale sensitivity even when margin discrimination is preserved. Fixed final-centered attenuation limits the impact on global weighted AUROC and can conceal intermediate sensitivity. This controlled case study supports a scoped robustness finding, not a universally preferred readout or calibration procedure.

## Runtime, capture and independent audit

- Native saved-job wall time **32m10s**. One actual model allocation on a single visible Tesla T4; platform setting T4x2, without VRAM pooling.
- Model loading **47.73s**; synchronized generation segments **1,207.45s**; assessment segments **240.92s**; combined generation+assessment **24m08.36s**. These are wall-time segments with synchronization and capture overhead, not isolated GPU-kernel timings. Scientific CPU readouts **14.55s**.
- Maximum recorded per-query PyTorch allocated/reserved GPU memory **7.451/7.563 GiB**, including the resident model. Model-loading transient peak and whole-device external allocations are not separately measured.
- Complete archive **1,141,449,417 bytes**, **4,116 members**,2000 encrypted receipts/records and80 manifests. Archive SHA256 `8756a5dc66564500d387f35dab13f142892c793fd1c5058b965146e25d79d9a4` matches the native receipt.
- Independent archive CRC/path/duplicate checks, every ciphertext hash/header binding, membership and nonce/key uniqueness, code/runtime/model-context/temperature/analysis identities, saved notebook cells and private settings PASS before unseal. Native logs contain all 80 chunk messages, no traceback or serialized scientific outcome fields; the printing paths contain only setup/provenance/counts.
- All 2,000 locally decrypted records pass prompt/ID/stop/evaluator/state/logit/probability/readout/IC checks. Final-row/top-right invariance is bitwise. Separate float64 mathematical audit, pairwise AUROC and10,000-draw paired-bootstrap replay PASS. Raw encrypted and decrypted file bytes are unchanged by analysis.
- The first failed setup used3m19s with zero model allocations. The two saved jobs therefore display35m29s in total; only the recovery executed the pretrained experiment. Local transfer/audit time is additional. SDK pagination later encountered a network reset after the complete archive was retrieved; separate native-log retrieval plus full archive SHA/CRC/member validation establishes all required artifacts are durable. No GPU repeat was needed.

## Limitations and remaining writing

This covers one pinned model, one train-source cohort, one reconstructed prompt/generation/evaluator protocol and fixed attenuation. The concrete original examples and full historical scoring environment are unavailable. The primary target is lexical rather than semantic correctness and is affected by reference wording and response length. Text/component deduplication cannot guarantee semantic independence or absence from pretraining; the bootstrap assumes sufficient query independence and conditions on observed class counts. Finite precision creates saturation/ties. Secondary comparisons are descriptive and do not support winner selection, multiplicity-free confirmatory claims or independently calibrated deployment thresholds. The practical-margin result does not extend automatically to other centers, prompts, datasets, models or operating policies.

The reference500, development500 and test2000 milestones are complete. **GO for writing this initial research result and preparing the MATH4995 presentation.** Remaining work is course-format integration, motivation/related-work citations from the October 14 plan, figure/caption selection, discussion of these limits, and presentation rehearsal. Further models/datasets, fallback D, alternative prompts or new research variants need separate authorization; none is necessary to report this completed study.

## Artifact and provenance index

- [Methods and provenance](METHODS_AND_PROVENANCE.md); [approved recovery notebook](MATH4995_kaggle_test2000_recovery_v1.1.ipynb), retained as execution provenance rather than a request to rerun.
- [Frozen result JSON](evidence/test_summary.json), [independent mathematical/statistical evidence](evidence/independent_supplement.json), [ciphertext audit](evidence/independent_public_capture.json), [main table CSV](evidence/method_comparison.csv), [cell diagnostics](evidence/independent_cell_diagnostics.csv), [layer summaries](evidence/layer_summary.csv).
- Seven figure families in [figures](figures/), each PNG/PDF/SVG. Primary effect; mean probabilities/cell discrimination; cell changes; scales/scores/AUROC; score pairs; coverage/saturation; attenuation contributions. Returned entry0 is embeddings,32 the unchanged final normalized state. Blank rank cells denote constant/undefined correlations. Difference-color display range is ±0.05 AUROC and rank-color range 0.75–1; numerical CSV values are unaltered. These display choices do not change any analysis.
- Protected local root: `outputs/phase33-execution-2026-10-24/`; complete ciphertext/raw provenance under `gpu-version-361691382/`, plaintext under `unsealed-test2000/`, query-level tables/arrays and full analysis gallery under `heldout-analysis/`. All remain outside Git. The existing private decryption key stays in its protected local location and was never uploaded.
- Inference source **327dfd84634dbb2d16d290e91fbc9742d097c639**; recovery notebook preparation **c9f8c31**. Original lock `6efc789d647798b3ef685907b90f4a0eabcf829b5c9c160def6e670e07a7666d`; approved ingestion-amended lock `88447d0536b73ce92f0f0c81d4206ca85097e950a6d1d1931908d137c3d119b4`. Reference temperatures remain `020f9f36b0bd32eea11e9af78011d513a7fa1846e0cc5d0ab2dcf5a08aedfd7c`; cohort/input hashes remain those in the appendix.
- Independent helper/method checkpoint **807ea20** preceded outcome access; approved transport correction **327dfd8** preceded any pretrained test inference; later capture-audit/diagnostic checkpoints **eeb7474**, **d815275**, **f2cc9b4** also preceded unseal. The original authors' source and existing Colab notebook remain unchanged. Git contains aggregate evidence, anonymous figures, code and reports only.
