# Revised draft for review

The report follows the approved [architecture](../docs/FINAL_REPORT_ARCHITECTURE.md) and [research freeze](../docs/FINAL_RESEARCH_FREEZE.md). It starts with the original IC score and a scoped audit of the published release. The matched layer/token comparison frames the aggregation question. The original held-out Phi and Qwen comparisons address readout normalization. Later sections use the captured results to explain rank movement, localize score shifts and test sensitivity to the lexical target and to numerical cutoffs.

## What changed

- The matched aggregation ablation replaces the earlier narrow emphasis on R0 versus R2. The report retains the large positive Llama–TriviaQA increment, the negative Llama–SciQ result and the smaller or unresolved increments elsewhere.
- Both mathematical propositions appear in the main text with assumptions, proofs and numerical applications. The report distinguishes per-score attenuation, net AUROC change, gross pair movement, relabeling sensitivity and policy coverage.
- Four publication-specific vector figures use the validated Portfolio B aggregates. The main table gives the original paired AUROC estimates and intervals. The appendices retain complete factorial point estimates, replay caveats, protocol and custody details, exact label optimization and secondary evaluation results.
- The [claim-to-evidence matrix](../docs/CLAIM_EVIDENCE_MATRIX.md) remains the provenance index. The December analyses use either released scores or previously unsealed captures. Each report section labels that evidence accordingly.

## Publication figure revision

The report renders the four figures at their final 5.5-inch width. Embedded axis labels are 9 pt, tick and legend text 8.5 pt, and panel headings 9.5 pt. The PDF uses embedded STIX fonts and vector paths. The archived figure files and all 24 recorded aggregate and figure hashes were verified.

| Figure | Previous axis labels | Revision |
|---|---:|---|
| Matched factorial | 4.19 pt | Separate row groups and distinctly labeled scales for the two forest plots |
| Pair-credit movement | 4.58 pt | Hatched losses, solid gains and open net diamonds on a common scale |
| Label sensitivity | 4.81 pt | Solid and dashed exact envelopes over a shared margin band and vertical scale |
| Threshold uncertainty | 5.62 pt | Compact paired interval plot with square and open circle markers |

Method notes moved into the captions. Figure coordinates were checked against the aggregate CSVs, including all 808 displayed label-envelope bounds. The pages and figures were inspected at reading size and the figure encodings were checked in grayscale. The experimental analysis was frozen throughout.

## Verification and course format

- NeurIPS 2026 preprint style verified by SHA-256. The report has 11 main-text pages, within HKUST's 8–12-page target. References and appendices follow. The title, abstract, explicit contributions, methodology, labeled displays and limitations are in the single PDF.
- The report built from the aggregate-only checkout. The private title block was tested using a throwaway identifier. The draft PDF has the author name and leaves the student ID for local entry.
- Cross-checked the reported effects and counts against the [held-out comparison](../capstone/phase4d/evidence/study_comparison.csv), [Portfolio B tables and receipts](../capstone/portfolio_b/evidence/) and [Phase 5 evidence](../capstone/phase5/evidence/). Independently checked the tie arithmetic as exact fractions and the coverage integral application via the saved score means and cell sums. Figure bytes match the recorded archive hashes.
- Rendered the full PDF for inspection. The final compile reports no unresolved citations or references and no overfull boxes. The two original experiment trees and protected evidence remain intact.

## Items for personal review

- Add your student ID locally using [the private build](README.md#private-course-copy). Inspect the title block of the single PDF to upload to Canvas under **Final Report** by 23:59 HKT on Tuesday, 22 December 2026.
- Confirm the first-person contribution statement matches your account of the project. Ask the independent reviewer to examine the practical-margin language, the exact interpretation of the tie bound, and the limitations of lexical correctness.
- The report retains the NeurIPS preprint title block and the full supporting appendix after the references. Confirm any mentor-specific formatting or content preferences during draft review.
