# Phase 2.1 evaluation and generation audit — v0.1

24 October 2026. Findings concern the **unchanged** twenty-query pilot, Kaggle 361508749. This audit does not relabel that pilot, generate new answers or implement G. Recommendations are pending approval in the [freeze proposal](PROTOCOL_FREEZE_PROPOSAL_v0.1.md).

## Four disagreements: verified records and separate qualitative review

[cases.json](evidence/cases.json) reproduces the complete questions, canonical references, **every original and normalized alias**, full generated outputs/token IDs, automatic labels and prompt messages for these four cases and the two capped cases. Its contents are copied from checksum-verified records. The judgments below are an **unblinded qualitative review by Codex**, not independent human annotation, new ground truth or an estimated semantic accuracy. Automatic labels remain exact-match 0 / canonical ROUGE proxy 1 / max-alias ROUGE proxy 1 in all four cases.

**odql_109 — entity identified; exact-match false negative relative to the question.**

Question: “Which 590 mile long river rises on France's 'Langres Plateau', enters Belgium at Givet, then flows across that country to Holland and thence to the North Sea?”

Output: **The Meuse River**. Canonical: `MEUSE`. Original aliases: `Meuse, France`; `Meuse department`; `Meuse (department)`; `MEUSE`; `Meuse (département)`; `Meuse (departement)`; `Department of Meuse`; `Meuse`.

Official normalization removes “The” but leaves “river,” so no entire-string alias matches. ROUGE-L F1 is 0.500. The answer names the intended river; several supplied aliases instead refer to a French department, demonstrating noisy entity-linking aliases. The International Meuse Commission describes its source on the Langres plateau and outlet in the Netherlands. [Commission report](https://meuse-maas.be/CIM/media/EspacePublic-Documents/Publications/2005/1922_CIM_RAPPORT_EN_V5.pdf?ext=.pdf). Qualitative judgment: semantically correct core answer; lexical evaluator behavior explains the disagreement.

**wh_2069 — full personal name versus noisy software aliases.**

Question: “Which German mathematician, physicist and astonomer (1777 - 1855) was involved in the first worldwide survey of the Earth's magnetic field and gives his name to a unit of magnetic induction ?”

Output: **Carl Friedrich Gauss**. Canonical: `GAUSS`. Original aliases: `GAUSS (program)`; `GAUSS (software)`; `GAUSS`; `GAUSS (programming language)`.

ROUGE-L F1 is 0.500; strict matching rejects the additional given names. Göttingen's university biography identifies the person, dates and relevant scientific fields. [University biography](https://www.uni-goettingen.de/de/62596.html). Qualitative judgment: semantically correct person; aliases reveal a wrong-entity-link artifact. Taking the maximum across these aliases can also accept an answer about software; more aliases are not automatically better semantic supervision.

**qw_2634 — specific venue versus venue plus location.**

Question: “The U.S. Masters, one of the four major championships in professional golf, is the only major championship that is played at the same course each year. Where has it been played since its inception in 1934?”

Output: **Augusta National Golf Club**. Canonical and sole original alias: `Augusta National Golf Club in Augusta, Georgia`.

ROUGE-L F1 is 0.7273. The supplied answer gives the named venue; the question does not explicitly demand the city and state as well. PGA identifies that club as the tournament's venue since 1934. [PGA history](https://www.pga.com/story/past-winners-of-the-masters-tournament). Qualitative judgment: sufficient, semantically correct venue answer; incomplete aliases cause the strict rejection.

**sfq_19244 — an under-specified target cannot express all valid years.**

Question: “Give a year in the life of English furniture designer Thomas Chippendale.”

Output: **Thomas Chippendale was born in 1718 and died in 1779.** Canonical and sole original alias: `1718 - 1779`.

ROUGE-L F1 is 0.3333. The response supplies two valid endpoint years rather than exactly one; it satisfies the core request while violating the short-answer format. The National Trust records the same lifespan. [Collection record](https://www.nationaltrustcollections.org.uk/object/514482). Qualitative judgment: relevant, factually supported answer with format noncompliance; the question/reference pairing is intrinsically inadequate for an exact string evaluator. A correct interior year such as `1750` would score zero under both exact match and this ROUGE reference. Do not add a special date-range rule after inspecting this example.

These selected disagreements cannot establish the error rate of either evaluator. There was no blinded annotation of all twenty answers or representative future population sample. No “corrected accuracy” is produced.

## Two responses at the generation limit

Both continuations contain exactly 64 generated tokens with no final stop ID. This verifies a limit hit, not that the final word or answer necessarily needed more tokens. The full texts and aliases are in [cases.json](evidence/cases.json).

| ID | Reference / answer content | Observed interpretation |
|---|---|---|
| `qw_15800` | Reference `Kashmir, northern India region`; answer begins “The high quality soft warm goat's wool, known as cashmere…” and eventually says “the mountainous region of Kashmir,” ending “…the harsh, cold” | Contains the expected core region, but repeats the question, adds claims and ends unfinished. Strict EM 0, canonical ROUGE F1 0.08696, both ROUGE labels 0. Core entity is supported by the reference; this audit does not certify all added claims. |
| `odql_12441` | Reference `MYSTERY`; answer explicitly chooses **“Adventures”**, then invents the three book titles | Wrong completion is already present before the limit. The response ends with sentence punctuation despite lacking a stop ID. Canonical ROUGE 0, max-alias F1 0.04878; all automatic labels 0. The publisher confirms *The Mystery of the Burnt Cottage*. [Publisher record](https://www.hachetteschools.co.uk/book/the-mystery-series-the-mystery-of-the-burnt-cottage/) |

The pilot's answer instruction already requests a short entity first and no extra words, illustrated by France/Paris and Hamlet/Shakespeare. Compliance is imperfect. There were **2/20 limit hits (10%)**, median generated length **6 tokens**, and mean **9.06 tokens** among the other eighteen (counts include a stop token when present). No causal cap experiment occurred. More tokens might finish the Kashmir sentence; they need not repair its strict-match rejection or ROUGE precision penalty, and may increase that penalty. The Blyton answer is already wrong. Neither case justifies treating every capped answer as incorrect, excluding capped rows or retrospectively rewriting answers.

**Recommended future generation policy:** preserve the existing authors' answer builder and the same two fixed answer examples; greedy decoding, batch one, no sampling, one beam, fixed maximum **128 new tokens**, original stop IDs `[32000,32001,32007]` and padding 32000. Score the entire decoded continuation after skipping special tokens and stripping surrounding whitespace. No first-line extraction, answer-span heuristic, newline stop, adaptive extension or retry based on correctness/confidence. Record actual stop reason, full IDs/text, count and cap flag. Retain capped rows in the primary denominator and report their frequency/label disagreements. This is a proposed budget change for new data, not a demonstrated remedy or the historical authors' policy. A further prompt revision requires a new version and fresh debugging data before reservation.

## Evaluators: known facts, reconstruction and recommendation

The pinned paper (§4.1 p.7) specifies greedy decoding and **ROUGE-L >0.3** for factual QA. It does not specify whether this is recall, precision or F1, the package/version, stemming/tokenization, canonical versus alias selection, answer postprocessing or the complete historical environment. Saved author labels and generated answers do not uniquely identify that procedure. The released evaluation code consumes binary labels; it does not supply their complete generator. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/3a07c3a67cfe50d3236b71fb674c7f30-Paper-Conference.pdf).

| Procedure | Status and recommended role |
|---|---|
| Canonical-reference ROUGE-L F1 >0.3 | **Recommended primary reconstructed baseline target.** `rouge-score==0.1.2`, `rougeL` rather than `rougeLsum`, no stemming, package tokenizer, full answer, unrounded F1, strict threshold. Preserve canonical value verbatim; no TriviaQA article normalization before ROUGE. Closest bounded operationalization of the reported criterion, not recovered historical evaluation. |
| Whole-answer official-alias normalized EM | Supplementary strict lexical target and continuity with the pilot. Existing implementation uses original plus normalized aliases; it matches the official normalization algorithm, but the official v1 evaluator's reference construction also supports `HumanAnswers`, absent in this HF schema. Do not claim the entire original official evaluator is recovered. |
| Maximum-alias ROUGE-L F1 >0.3 | Supplementary alias-sensitivity target. Freeze references as canonical plus original and normalized official aliases, deduplicated as strings. Helpful for missing surface forms; noisy aliases may accept incorrect entities. |
| Official-style token F1 | Continuous supplementary lexical-overlap diagnostic, max across the same frozen alias set after official normalization. No newly optimized threshold or new binary primary label. |
| Qualitative semantic review | Separate ambiguity/error notes only. No LLM judge or unblinded manual corrections in the primary labels. A future representative, score-blinded human audit would need its own sampling/rubric. |

The official evaluator defines normalized exact match and token F1; Google's package separately defines LCS-based ROUGE and supports precision/recall/F1. [Official TriviaQA evaluator](https://github.com/mandarjoshi90/triviaqa/blob/master/evaluation/triviaqa_evaluation.py), [ROUGE implementation](https://github.com/google-research/google-research/blob/master/rouge/rouge_scorer.py). Installed ROUGE module hashes are retained in the proposal for the reconstructed computation.

CPU synthetic fixtures demonstrate limitations: `not Meuse` still gets canonical F1 0.6667; `1718 1900` against `1718 - 1779` gets 0.5; `1750` gets 0. These are invented counterexamples, not model outputs. Lexical correctness remains a proxy for semantic correctness. Selecting ROUGE here follows the paper's stated target, **not** whichever evaluator gives IC a favorable AUROC: in the debugging pilot IC AUROC actually falls from 0.679 (EM) to 0.540 (either ROUGE proxy).

## Self-assessment and historical limits

Two shots for Phi and the system wording are paper-supported; the actual examples are not released. China/Yes and private-banknote/No, their order, the precise chat serialization and removal of the terminal literal ` </Question>` are declared reconstruction choices. The resulting selected positions are `[-3,-2,-1]`: one actual final question token and two chat suffix markers, **not three lexical question tokens**. Keep all 33 returned entries and Yes/No IDs 3869/1939. This differs deliberately from the current high-level API's two-position behavior, and the modes must not be pooled. Full templates and hashes are in [proposal.json](proposal_v0.1.json).

Pinned weights, tokenizer and inspected library code make the new procedure reproducible; they do not establish the authors' original weights/library/hardware/precision/chat-template combination. The concrete exemplars and complete historical scoring environment remain unavailable. The ten-query dual-mode smoke diagnosed this mismatch; it did not recover a unique historical protocol.

## Checks and disposition

[CPU receipt](evidence/cpu_validation.json): all twenty frozen automatic labels and both ROUGE scores reproduced; all prompt plans rechecked with the pinned cached tokenizer; proposed 128-token budget fits these twenty prompts; all 84 files in the downloaded pilot directory and the original archive remain unchanged. Exposure counts were computed from question identifiers/text only; no future outputs or labels were read, no cohort selected, and no G variant calculated.

**No-go for the larger run now.** Approval is needed for the evaluator, future generation budget and source-split change; clean cohort eligibility remains to be demonstrated. See the [reservation plan](DATASET_RESERVATION_PLAN_v0.1.md) and [freeze proposal](PROTOCOL_FREEZE_PROPOSAL_v0.1.md).
