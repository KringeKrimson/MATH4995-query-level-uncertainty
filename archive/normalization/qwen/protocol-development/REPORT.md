# Phase 4B — prospective Qwen preparation

26 October 2026. **GO for a separately authorized pretrained development100 run. No pretrained model was loaded or run in this phase. No test model outcomes were accessed; none exist.** Preparation/reservation/CPU validation are complete. The entire completed Phi/Phase4A tracked tree remains unchanged from4c076f9.

## Final protocol and license

[Protocol v1.0](PROTOCOL_v1.0.md), [machine-readable protocol](protocol_v1.json), [frozen code/statistical lock](analysis_lock_v1.json). Pinned Qwen2.5-3B-Instruct and tokenizer revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`; all nine metadata/tokenizer hashes match Phase4A. The pinned Research License explicitly permits non-commercial research/evaluation; the proposed academic use fits that scope subject to its terms. It is not Apache2.0. The model is ungated, so there is no Hugging Face sign-in/license-click blocker. No weights are redistributed in Git or the source input. License/attribution accompany any future exported model readout context.

Qwen-specific adaptation is explicit:37 returned entries, width2048, final learned-gamma RMSNorm ε10⁻⁶, tied bias-free head, Yes/No9454/2753, native ChatML, last-six positions, fresh neutral greedy128 configuration, common CPU float32 scientific projection/sigmoid and float64 aggregation. Final entry36 is never normalized again. The separate native FP16 branch is a precision diagnostic. Both readouts share all states/answers/labels/positions/weights.

The last six positions contain one question token and five structural tokens. The last-three structural positions receive **99.9910899%** of token mass; the direct question-token weight is **1.0018×10⁻¹¹**. Final layer mass is72.1335%, and top-right joint mass52.0324%. This reads question-conditioned suffix states rather than averaging question content directly. Offsets/order verify that the full question precedes the suffix; random-model attention and sensitivity tests independently verify its causal availability. Exact weights and interpretation are documented, without retuning them.

## Prospective reservation

**100 development +2,000 sealed test**, selected deterministically using the predeclared Qwen seed, without model outputs or answerability stratification. [Complete counts and intersections](RESERVATION.md), [metadata manifest](cohort_manifest_v1.json), [reservation receipt](evidence/reservation.json).

87,622 source rows→87,378 exact-text representatives→87,378 Qwen-eligible→86,541 after historical exclusions→86,539 after debug32→83,461 after all Phi3000 and additional CPU-fixture exclusions→**81,547 clean component representatives**. Exactly2,100 selected. Every partition/exposure/Phi ID, hash and component intersection is zero. Two earlier Phi-specific tokenizer rejections are valid under the frozen Qwen eligibility rule, explaining the two-component increase over the old-pool subtraction estimate. The source and exclusion graph rules are unchanged.

Raw private inputs stay under `outputs/qwen-cohort-v1/`,0700 directories/0600 files; the test payload and dedicated private key never enter the development input bundle or Git. Source/exposure hashes were reverified. A separate CPU replay reproduces the entire deterministic ordering and all2,100 prompt plans. This is a fresh controlled train-source experiment, not direct historical Table1 reproduction or a guarantee against pretraining contamination.

## Implementation and CPU validation

Separate [adapter](adapter.py), [workflow](workflow.py), [statistics](statistics.py) and [development analyzer](analyze_development.py); no edits to the completed Phi/author pipelines. [Validation evidence](evidence/cpu_validation.json).

Passing tests cover tiny randomly initialized CPU Qwen native states/norm/tied head, active gamma/head export, causal masking/question sensitivity, byte-identical message templates and native token positions, full-size **synthetic**37×1×6×2048 caches, independent float64 R0/R2 projections, exact final-row reuse, probability/IC/components/RMS tolerances, evaluator/empty-EOS/cap behavior, physical-newline U+0085 regression, atomic checkpoint round trips, duplicate-write rejection, corruption detection, chunk-sidecar recovery, authenticated synthetic encryption, blocked unauthorized run flags, resource failures and an independent10,000-draw paired bootstrap replay. No actual Qwen3B tensor values or pretrained predictions were needed.

Checkpoint round-trip testing exposed a tuple/list offset-storage mismatch; storage was made JSON-stable before freezing. Token IDs, positions, prompt text and reservation plan hashes were unchanged. No scientific parameter or tolerance was adjusted to obtain passing tests. The final dev100 CLI tokenizer preflight also passes with no model loading or test-input access.

The primary frozen analysis remains R2−R0 weighted AUROC, ±0.01 margin,10,000 paired class-stratified query percentile draws, PCG64 seed4995, linear quantiles; intermediate-only/naive/selection/evaluator/numerical diagnostics are descriptive. Test and development classifications are separate; no favorable-metric gate exists.

## Kaggle preparation and persistence

[Private development100 notebook](MATH4995_kaggle_qwen_development100_v1.ipynb), [UI/execution/recovery guide](KAGGLE_GUIDE.md), [pinned preparation receipt](evidence/notebook_preparation.json). Notebook cells are unexecuted, launch switch **False**. Private source/development payload prepared locally at `outputs/qwen-development100-input-v1/`; it has not been uploaded. No Kaggle job or kernel submission was made. Offline Git bundle inputs remove the need for GitHub tokens/Secrets.

After separate authorization, one private Save Version→Save & Run All executes first10 with audit, then100 on the same model load, chunks25, independent final CPU replay and exploratory statistics. Exact-identity complete checkpoints allocate no model. Ordinary failures archive available output; hard VM loss before Kaggle captures outputs can still lose unsaved work. No automatic retries, regeneration or test launch.

## Risks and next action

- **Pretrained GPU behavior remains unverified.** Estimated8–11GiB working memory and10–30minute first session are allowances, not measurements. Actual model cast finiteness, native hooks, runtime, reserved memory and quota must pass future gates.
- Reserved memory must remain **<13GiB**. First10/subsequent development measurements must project test compute≤4hours using the frozen loading+20%-allowance formula. No quantization/offload/model change is silently permitted. Loading and per-query peaks are recorded separately.
- Native FP16 and common float32 computations need not be identical. Saturation/roundoff are diagnosed under the fixed tolerances; a failing gate stops rather than being loosened.
- Template states dominate the fixed weights. Causal access does not prove faithful use of question information. Qwen and Phi representations, tokenizers, epsilon/gamma, grid widths, answers and label distributions differ; only **within-model** R0/R2 is isolated.
- The primary target remains reconstructed lexical correctness. A new architecture does not resolve semantic-label validity, dataset generality or pretraining contamination. An unfavorable/inconclusive future result remains valid, with no outcome-driven sample expansion.

**Next permitted milestone requires a new instruction:** authorize exactly the prepared pretrained Qwen development100 batch, then upload/import the private prepared payload/notebook, enable its launch switch, execute once, download and independently validate. Test2000 remains separately unauthorized after that. No authentication, license UI or other manual action is needed to finish this preparation; later account verification may require the holder if Kaggle requests it. Ordinary upload/import can be performed by an agent at that authorized stage.
