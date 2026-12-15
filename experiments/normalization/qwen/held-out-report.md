# Phase 4D — prospective Qwen held-out2000 result

**PASS: one completed pretrained experiment, all 2,000 independent scientific audits and the frozen primary analysis.** Executed and locally validated27 October 2026 (Hong Kong). [Private Kaggle version362611854](https://www.kaggle.com/code/sushobhanrai/math4995-qwen-test2000-sealed-v1?scriptVersionId=362611854); [execution receipt](evidence/execution_receipt.json); [complete aggregate summary](evidence/summary.json).

The primary weighted-IC R2−R0 AUROC difference is **+0.00188551**, 95% paired class-stratified percentile interval **[+0.00083134, +0.00297077]**. The entire interval lies strictly inside the frozen±0.01 margin, supporting a **practically small difference under the predeclared criterion**. It also excludes zero positively: R2 has a detectable small advantage on this lexical target. Practical smallness is not inferred from failing to reject zero. No setting or sample size was changed after unsealing.

## Execution, preservation and independent validation

Exactly the reserved 2,000 questions, 80 immutable chunks of25, one batch session and one model allocation were used. The private source/development dataset, completed development capture and exact reserved test input were attached; no private key was uploaded. Save Version → Save & Run All used source `40a3c9b`, Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, pinned Python3.11.13/PyTorch2.6.0+cu124/Transformers4.49.0. Kaggle allocates T4×2; the process asserts one visibleT4, selectsGPU0 and does not pool VRAM. All saved notebook cell sources match the authorized execution copy. Only the launch flag changed from the prepared notebook. Historical preparation-only markdown is retained and superseded by the explicit Phase 4D authorization.

The [frozen protocol](../phase4b/PROTOCOL_v1.0.md), [configuration](../phase4b/protocol_v1.json) and [analysis lock](../phase4b/analysis_lock_v1.json) specify native ChatML, unchanged prompt-message examples, greedy 128-token generation with EOS IDs 151645/151643, and six assessment positions. The tied output head uses Yes 9454 / No 2753. Nonfinal full RMSNorm uses pretrained gamma and epsilon 1e−6; scientific projections use float32 and fixed end-centered alpha 1 aggregation uses float64. No final-state renormalization or parameter fitting occurs.

This is the prospective Qwen cohort from the pinned official TriviaQA train source, reserved label-blind with its separate 100-query development partition. The [reservation audit](../phase4b/RESERVATION.md) excluded prior debugging, inspected authors' records, prompt/CPU examples and all 3,000 Phi research questions/components before deterministic reservation. The exact test input and every token plan were reverified before submission. No development/test pooling, substitutions or post-outcome eligibility changes occurred.

The stale live page initially continued showing Running after the batch had finished; refreshing the saved version showed success. Draft-editor authentication warnings did not trigger resubmission. Download-network timeouts and automatic permission-review timeouts occurred after completion. The user explicitly reconfirmed inbound transfer. Bounded verified byte ranges recovered the same immutable archive, without a new GPU run or scientific intervention. The checksum reference is the exact archive receipt printed in the completed notebook and downloaded native execution log; retrieval of the separate root receipt file hit listing-network timeouts. This distinction is preserved in the receipt.

The **1801889003-byte** archive passed full SHA256 `a555689a04a84573ce07362461248318e6e019ca3950450ce634526d19970b27`, CRC, 4120 unique/path-safe members, exact 2,000 IDs/80 chunks, source/model/tokenizer/runtime identities, active learned head/gamma equality to development, ciphertext receipts and binding, 2000 unique nonces and wrapped keys, empty staging, and absence of plaintext outcome files/log fields. The [public integrity gate](evidence/public_gate.json) passed before key access and was repeated in the unsealing process.

Locally authenticated records each passed the original frozen validator before atomic protected persistence. This checked source questions/references/aliases, complete message bytes/native serialization and token plans, generated token IDs/full decoded answers/EOS and cap contract, every automatic evaluator, 37×1×6×2048 FP16 states, 37×6 readouts, native final-normalization hook identity, RMS provenance, head/gamma identity, common scientific float32 projections/native FP16 diagnostics, bitwise shared final logits/margins/probabilities, and float64 IC reconstruction. The [all-record unseal receipt](evidence/unseal_validation.json) was required before analysis.

A second complete audit independently reconstructed all 2,000 projections in NumPy float64 before statistics: maximum margin error3.14e-05, maximum tolerance fraction0.1117, sigmoid error8.93e-08, IC error3.33e-16, attenuation error1.67e-16. Native softmax replay error0.0002442 stayed below0.001. [Numerical audit](evidence/independent_numpy_scientific_audit.json). No acceptance tolerance was relaxed. Independent pair-count AUROCs and a pair-matrix replay of all 10,000 bootstrap draws agree with the frozen statistics within1e−12. The only post-analysis code edits add fixed supplementary CSV diagnostics and shorten a clipped figure title; they do not change inference, labels, primary statistics or any locked source.

## Main results and selection

The fixed primary correctness target is canonical-reference, full-answer ROUGE-L F1 strictly>0.3: **742 positives, 1258 negatives; lexical accuracy37.10%**. It is a reconstructed lexical target, not a semantic correctness adjudication or recovery of the exact historical evaluator.

|Readout|R0 AUROC|R2 AUROC|R2−R0|Spearman|Top-quarter overlap|Churn|Accepted lexical errors R0/R2|
|---|---:|---:|---:|---:|---:|---:|---:|
|Weighted IC (primary)|0.661261|0.663147|+0.001886|0.999186|486/500|2.8%|221/219|
|Intermediate-only|0.667430|0.666401|-0.001028|0.986387|445/500|11.0%|222/222|
|Naive average|0.652851|0.650328|-0.002523|0.936570|415/500|17.0%|228/232|
|Shared top-right|0.650896|0.650896|+0.000000|1.000000|500/500|0.0%|225/225|

Only weighted IC is the frozen primary inferential contrast. The other rows are predeclared descriptive diagnostics. Churn is `1−overlap/500`; both accepted sets have exactly500 queries. Ties use the predeclared question-ID hash rule. Weighted scores each have2000 unique values and no exact ties. Strict pair reversals among1999000 unordered query pairs are19303 weighted, 84886 intermediate-only, 217752 naive and0 shared-top-right. These are ranking observations, not additional confirmatory tests.

![Frozen primary contrasts](evidence/primary_contrasts.png)

Each interval is that study's own paired class-stratified95% percentile interval. The Qwen development row remains exploratory. Cohorts and correctness distributions differ; the figure is not an architecture-effect comparison or a pooled estimate.

## Mechanistic interpretation

Let `F` be the final returned row averaged with the fixed token weights, and `J_v` the nonfinal-entry weighted mean renormalized to unit mass. For each query and variant:

`IC_v = 0.7213349068959932 × F + 0.2786650931040068 × J_v`

`IC_R2 − IC_R0 = 0.2786650931040068 × (J_R2 − J_R0)`.

The shared final row is preserved exactly; it receives no additional normalization. R2 normalizes only entries0–35 with the pretrained final gamma/epsilon; entry36 stays native. This yields a deterministic72.13% reduction in absolute score differences relative to the intermediate-only difference. Mean absolute changes are0.192784 intermediate-only and0.053722 weighted; maxima0.910222 and0.253647. The scalar identity does **not** imply a corresponding bound on AUROC or guarantee identical ordering. Empirical weighted ranking stability and the primary interval are separate findings. Small AUROC sensitivity also does not imply small absolute score changes or calibrated confidence.

![Deterministic attenuation and paired scores](evidence/attenuation_and_scores.png)

The frozen six-position window remains the last question token plus five ChatML suffix tokens;37 returned entries are retained. Last-three structural positions carry99.9911% of token weight; direct weight on the question token is≈1.002×10⁻¹¹. Later suffix states have the question in their causal context; entry0 embeddings themselves do not mix that context. No position was selected from these outcomes.

Across444000 query×entry×position cells, R0 has0 exact zeros and1 exact one; R2 has0 zeros and4018 ones. Five cells per variant are constant across queries. Probability-versus-margin AUROC differs in56 R0 and113 R2 cells: finite-precision sigmoid ties can alter rankings even away from exact endpoints. [All222 cell diagnostics](evidence/cell_diagnostics.csv). No saturated cell was removed or substituted.

![Full retained readout means and differences](evidence/readout_heatmaps.png)

## Evaluator, generation and precision diagnostics

|Automatic target|Positives /2000|Accuracy|Disagreements with primary|Weighted AUROC R0/R2|
|---|---:|---:|---:|---:|
|Canonical ROUGE-L>0.3 (primary)|742|37.10%|0|0.661261 /0.663147|
|Strict official-alias EM|610|30.50%|188|0.646505 /0.648981|
|Maximum-alias ROUGE-L>0.3|837|41.85%|95|0.663374 /0.665137|

Strict EM has160 primary-only and28 strict-only positives. Max-alias ROUGE adds95 positives and loses none. Mean continuous max-alias token F1 is0.366235. These automatic disagreements demonstrate target sensitivity; they do not establish which evaluator is semantically right. No manual semantic labels were introduced and no saved answer or label was corrected. The256-query union of disagreements, with complete questions/canonical answers/aliases/generated text, remains protected locally for inspection.

All2000 generations ended with EOS; zero empty answers andzero128-token caps. Token counts including stop:minimum2, median4, 95th percentile8, maximum127, mean4.6295. The longest response ended just below the budget; this does not establish that128 tokens is universally sufficient. The fixed full-answer policy was used with no extraction, retries or per-example changes.

Native FP16 diagnostic AUROCs are0.661239 weighted, 0.667408 intermediate-only, 0.652849 naive and0.650942 top-right. The common scientific float32 R0 result remains the primary baseline. Maximum native/scientific absolute differences are0.007879 in P(Yes), 0.040604 in logits and0.004075 in weighted IC; mean absolute IC difference0.000202. Native and scientific computations are separately preserved, not claimed bitwise identical.

## Actual resources

|Measurement|Actual|
|---|---:|
|Kaggle saved-job wall time|1295.9s (21min36s)|
|Model load including download|36.958s|
|Generation|435.539s|
|Assessment|122.612s|
|Scientific CPU readout|12.193s|
|Sum of complete query compute|621.556s|
|Peak GPU allocated /reserved|5.903 /7.490 GiB|
|Model allocations /visible active GPUs|1 /1 T4|

Both frozen resource limits passed:reserved memory<13 GiB and wall time<4h. Wall time also includes setup, the independent development prerequisite audit, checkpoints/encryption, packaging and output capture. Those components cannot be isolated into exact timings from the saved timers. Local artifact-transfer/permission delays are separate and caused no new inference. Final chunk80 was logged at1116.507s; the native batch completed at1295.9s.

## Comparison with the completed Phi study

|Within-model quantity|Phi held-out2000|Qwen held-out2000|
|---|---:|---:|
|Primary lexical accuracy|47.0%|37.1%|
|Weighted R0/R2 AUROC|0.637533 /0.639276|0.661261 /0.663147|
|Weighted difference|+0.001743|+0.001886|
|Frozen95% interval|[−0.005644, +0.009007]|[+0.000831, +0.002971]|
|Intermediate R0/R2 AUROC|0.642621 /0.616739|0.667430 /0.666401|
|Naive R0/R2 AUROC|0.647471 /0.605520|0.652851 /0.650328|
|Weighted/intermediate churn|13.2% /31.6%|2.8% /11.0%|
|Mean absolute weighted/intermediate score change|0.122087 /0.438112|0.053722 /0.192784|

Phi's held-out primary result stays frozen confirmatory; its intermediate mechanism/locality analysis is explicitly post-hoc exploratory. Qwen development100 stays exploratory; the Qwen held-out primary contrast was prospective, with predeclared secondary diagnostics. [Comparison data and inferential-status fields](evidence/study_comparison.csv).

Both primary intervals satisfy their original±0.01 criterion. Qwen supports the small weighted-AUROC sensitivity finding, with larger intermediate than weighted score/ranking/selection changes. It does **not** reproduce the substantial Phi intermediate-only/naive AUROC losses:Qwen's descriptive changes are only−0.001028 and−0.002523. The full Phi disruption pattern therefore should not be generalized. The positive development naive-AUROC change also does not carry over; it remained exploratory and did not tune the test protocol.

Architecture, tokenizer, native serialization, retained positions, prompt conditioning, answers, cohorts and lexical-label prevalence differ. Only each model's R0/R2 comparison controls shared model states/answers/labels/aggregation. Cross-model score or AUROC differences do not causally isolate architecture or normalization. This is an independent controlled validation, not exact historical paper reproduction. Concrete historical self-assessment examples and the complete historical scoring environment remain unavailable. A single task and reconstructed lexical target still limit generalization; two architectures do not establish universal IC robustness. The normalization/locality operations themselves are not claimed novel.

## Durable artifacts and replay

Protected raw artifacts are under ignored `outputs/phase4d-execution-2026-10-27/`:

- `range-download/math4995-qwen-test2000-sealed-v1.zip`:complete canonical encrypted archive.
- `raw/math4995-qwen-test2000-sealed-v1/`:verified sealed capture, 80 chunks, receipts and source/model/runtime/head/gamma provenance.
- `local-unsealed/`:authenticated plaintext records and selected tensors, owner-only directories/files; private key remains separately under `outputs/qwen-cohort-v1/keys/`.
- `analysis/`:complete local aggregate analysis, private per-example CSV and evaluator-disagreement file.
- `saved-notebook/`, `small-download/`:saved source/metadata, native execution log and receipt reference.

No raw question, plaintext outcome, tensor, model weight, credential or private key enters Git or a new external upload. Only aggregate tables/figures, CPU helpers and provenance receipts are committed. Existing authors' code, Phi results, Phase 4A/4B locks and Colab fallback are unchanged. The original prelaunch/completion receipts remain historical evidence; the final execution receipt supersedes their pending status.

CPU replay after the validated local unseal:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python capstone/phase4d/analyze_heldout.py \
  --unsealed outputs/phase4d-execution-2026-10-27/local-unsealed \
  --sealed outputs/phase4d-execution-2026-10-27/raw/math4995-qwen-test2000-sealed-v1 \
  --data outputs/qwen-cohort-v1/sealed/test2000.jsonl \
  --out outputs/phase4d-execution-2026-10-27/replay-analysis
```

The verification/unsealing helper requires the complete archive, receipt, native log, saved/authorized notebooks and development context; its public-only mode never opens a key. The explicit local-unseal mode repeats the full public gate first. Reusing an existing decrypted checkpoint validates it without regeneration. Analysis never loads pretrained weights or performs inference.

## Project decision and remaining writing

**The authorized Phase 4D experiment is complete. Stop further GPU experimentation.** The defensible contribution is a mathematical attenuation explanation plus a controlled two-architecture observation of practically small weighted discrimination sensitivity, with clearly different intermediate/selection behavior and lexical-evaluation limitations. No frozen primary result is replaced or reclassified.

Remaining work is to integrate the locked methods and cohort-exclusion chronology into the capstone, write results/discussion using these tables and figures, and prepare slides separating deterministic attenuation, empirical AUROC robustness and selection/semantic limitations. Review the bounded claims and evaluator limitations with the mentor. No new model, dataset, prompt/alpha search, fallback study or sample expansion is needed for this authorized milestone. No manual execution or authentication action remains.
