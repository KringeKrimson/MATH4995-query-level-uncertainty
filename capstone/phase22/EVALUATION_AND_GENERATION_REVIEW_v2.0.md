# Debug32 evaluation and generation review v2.0

24 October 2026. All judgments below are qualitative interpretations of already exposed debugging outputs, separate from automatic labels. No labels, saved answers, prompts or policy were changed. No external fact adjudication or new semantic evaluator was performed. Full source questions, canonical references, original/normalized aliases, complete outputs, token IDs and numerical labels for every flagged row are preserved in [review evidence](evidence/qualitative_debug_review.json); all 32 are in the [comparison table](evidence/comparison.csv).

## Four primary versus strict-alias disagreements

All four have primary/max-alias ROUGE=1 and strict EM=0. They appear to express the reference answer with allowed alternatives, paraphrase, omitted annotations or changed list order; this is a manual interpretation, not relabeling.

| ID and full question | Canonical reference (the sole original alias here) | Full generated answer | Canonical ROUGE-L F1 | Manual interpretation |
|---|---|---|---:|---|
| `wh_480`: Name one of the two 'Great Lakes' that Niagara Falls lies between? | `ONTARIO or ERIE` | `Lake Erie` | 0.4000 | Names a reference alternative. Whole-answer EM cannot interpret “or.” |
| `qw_11083`: Irish-born Colonel Thomas Blood is best known for what activity in 1671? | `Trying to steal the Crown Jewels from the Tower of London` | `He attempted to steal the Crown Jewels from the Tower of London.` | 0.8696 | Direct paraphrase, rejected by whole-string EM. |
| `tb_2010`: In 1876, a young Austrian student dissected hundreds of eels in search for the male sex organs. Conceding failure, he turned to other issues in frustration. Who? | `Sigmund Freud (1856-1939)` | `Sigmund Freud` | 0.6667 | Correct reference name, omits its parenthetical dates. |
| `qg_4462`: Flight 19, consisting of 5 TBM Avenger torpedo bombers disappeared on December 5, 1945, a presumptive victim of The Bermuda Triangle. Name the 3 points that mark the boundaries of the triangle. | `miami, puerto rico, and bermuda` | `Miami, Florida; Bermuda; Puerto Rico` | 0.6000 | Same three reference locations, reordered with an extra geographical qualifier. |

Canonical versus maximum-alias ROUGE has **zero binary disagreements**. This does not establish semantic correctness of either procedure.

## Cases where all binary evaluators remain negative

Agreement between lexical evaluators does not imply agreement with meaning. These observations explain why the frozen target must continue to be described as lexical correctness.

- `bb_3576`, the Greek-based name for the second character in drama: reference **Deuteragonist**. The 109-token answer explicitly supplies “deuteragonist” and then explains it; full-answer ROUGE F1 is only **0.0294**. This is a clear length-denominator effect relative to the supplied reference.
- `sfq_10699`, decade of the naval Battle of the Saints: reference **1780s**, answer **“The naval Battle of the Saints took place in the 1780s.”** F1 **0.1667**; the exact answer is embedded in a sentence.
- `qb_554`, “Theology is the study of what?”: reference **God and religious beliefs**; answer **“Theology is the study of the divine, religious beliefs, and the nature of God or gods.”** LCS F1 **0.2000**, supplementary bag-of-token F1 **0.4706**. The core definition appears equivalent, while order and length affect LCS.
- `sfq_22270`, “Give a year in the life of composer Frederic Chopin.”: reference/alias **1810-1849**, answer **1830**. The answer is inside the supplied interval, but every lexical score is zero. The frozen evaluator does not implement numerical interval semantics.
- `sfq_24892`, Wiener Schnitzel meat: reference **Veall**, aliases **Ray Veall / Veall**, answer **Veal**. A suspected reference typo/entity-link issue; it was not corrected or externally adjudicated.
- `dpql_1984`, job of a punkah wallah: reference **Waving a Fan**; answer describes operating a cooling fan, F1 **0.1333**. Core function overlaps, but its added “hand-held” characterization needs qualification; no unqualified semantic-correct judgment is made.
- `qw_3979`, Great Fire duration: “about” **3 and a half days** versus **four days**. Approximation ambiguity is recorded without inventing a new tolerance.
- `sfq_10140`, dartboard “scoring sections”: **Eighty Two** versus **20**. Potential difference between scoring regions and numbered sectors; not adjudicated or corrected.
- `sfq_17876`, map battle symbol: **CROSSED SWORDS** versus a **cross with a sword** description. Partial/possibly different meaning, not automatically treated as equivalent.

These are not a hand-labeled accuracy estimate. Manual selection of interesting cases is unsuitable for estimating a population error rate. No primary labels are overridden and no candidate train outcomes were examined.

## Generation policy review

All 32 continuations ended on the approved EOS tokens, none were empty and none reached the 128-token cap. Lengths including EOS: min 3, median 11.5, mean 22.75, max 118. Three exceeded the old 64-token budget:

| ID | Tokens | Output behavior | Automatic primary label |
|---|---:|---|---:|
| `bb_3576` | 109 | Exact reference term plus a long explanation; full output retained | 0 |
| `bt_1994` | 118 | Long answer about Hamlet rather than reference “To join the Royal Marines” | 0 |
| `qw_6803` | 114 | Long answer about a different racing event rather than reference “Speedway” | 0 |

No generation correction follows from these observations. **Retain the approved fixed 128-token budget, unchanged prompt/examples/stops, full-answer evaluation and all rows.** No adaptive cap, answer extraction, retries or example-specific cleanup. The fresh cohort does not permit a paired causal comparison against the previous 64-token pilot. No hits in 32 leaves substantial uncertainty about population cap frequency (one-sided independent-binomial 95% upper bound 8.94%).

The short-answer prompt does not guarantee concise output. Verbosity can systematically reduce whole-answer F1 against short references even when the answer term appears. Dataset annotations can also encode alternatives, intervals or errors that lexical scorers cannot interpret. These are known limits of the approved reconstructed target, not a reason to silently optimize prompts or evaluators using debugging outcomes. An alternative semantic or extracted-answer study would require a new prospective policy before research reservation.
