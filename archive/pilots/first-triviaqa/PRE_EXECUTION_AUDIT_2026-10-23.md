# Pre-execution protocol audit

Decision: **consistent for one explicitly exploratory twenty-query debugging pilot**. No substantive unresolved decision blocks this limited run. The user's October 23 conditional authorization applies; there is no authorization here for the 3,000-query study or Extension G.

Evidence: pinned paper SHA-256 `d6c22bd0579325467b467a50875485d872746aa27bb51e4657c85e3317d0ae7e`, §4.1 p.7 / Appendix B p.16; author code `5c15b32a6f9f36688098d0a749cb68bad11e9f23`; preserved October 14 expanded research plan; pilot source `8336a91175e76c2546afc99b563d0d93151d2fd4`; notebook, config, runner and cohort manifest inspected before launch.

| Item | Audit finding |
|---|---|
| Self-assessment examples | Paper supports two shots for Phi and the system instruction. Actual exemplars are unreleased. The pilot's China/Yes and private-banknote/No pair is newly defined and fixed; it is not attributed to the paper. |
| Answer generation | Released short-answer builder is reused. Actual historical examples, token limit and stop configuration are unknown. The pilot explicitly freezes separate France/Paris and Hamlet/Shakespeare examples, greedy decoding, 64-token cap and pinned stop IDs. |
| Correctness labels | Primary strict full-answer official-alias exact match differs from the paper's ROUGE-L >0.3 target. Keep primary labels unchanged. Compute named canonical-reference and max-alias ROUGE-L F1 proxies on identical saved answers only for evaluator-disagreement diagnostics. Exact authors' ROUGE reproduction is not claimed. |
| Token extraction | `REFERENCE_POSITION_RECONSTRUCTION_WITH_TWO_EXAMPLES`: remove only literal closing suffix, preserve authors' lower-level calculator, select the final three positions including chat-end/assistant markers. The current public API's two-position behavior is not this pilot's mode. The preceding GPU smoke established that the choice matters. |
| Scoring | Original FP16 backbone/head/softmax and original IC, final/final centers, locality 1; all 33 returned entries, Yes 3869 / No 1939. No normalization variants or tuning. |
| Debug reservation | Twenty fixed unique official validation IDs, source hashes, seed and aliases are bundled; role is `debug_only`. All twenty hashes, examples and previously inspected authors' queries must be excluded when a future G cohort is prospectively reserved. No held-out partitions are created or read by the pilot. |
| Provenance | Each record saves complete separate prompts/messages/token IDs, greedy continuation/text, aliases/label, all three scores, 33×3 probabilities, weights and positions. Tensors save selected states/logits/margins/RMS diagnostics; compact context saves gamma/epsilon/head rows/config. Source/library/runtime manifests, checksums, per-question archives and resume identity checks remain active. |
| Statistics | Twenty-query accuracy and AUROC are exploratory. Paired class-stratified bootstrap intervals are conditional on class counts and may be wide/unstable; undefined one-class AUROC stays null. No test-set or paper-table claim. |

Only documentation/evaluator reporting is clarified in this audit. The notebook's pinned scientific source, cohort, generation policy and primary label/score computation are unchanged. The successful GSM8K smoke will not be rerun.

Paper: https://proceedings.iclr.cc/paper_files/paper/2026/file/3a07c3a67cfe50d3236b71fb674c7f30-Paper-Conference.pdf
