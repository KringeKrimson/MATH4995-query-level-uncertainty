# Development evaluator/generation review — labels unchanged

24 October 2026. This is a bounded qualitative review after the complete development500 independent audit. Automatic labels remain authoritative for the frozen experiment. Manual interpretations below are neither new labels nor a semantic-accuracy estimate.

## Automatic sensitivity

Canonical ROUGE-L F1>0.3 gives226 positives; strict alias EM185; maximum-alias ROUGE248. Canonical/strict disagree53 times:47 canonical-positive/strict-negative and 6 canonical-negative/strict-positive. Maximum-alias ROUGE adds22 positives, with no canonical-positive removal because canonical is in the maximization set. Token F1 remains continuous(mean 0.464197); no binary threshold was invented.

Full questions, canonical references, complete original/normalized aliases, generated continuations and labels are saved privately in `outputs/phase32-execution-2026-10-24/independent-analysis/qualitative_cases_private.json`. To avoid performance-directed case choice, within each disagreement category the review takes the first3 by SHA256(cohort_seed+':'+ID); it also reviews all 6 strict-only positives and all 4 capped answers. Two cases recur across categories:16 category entries /14 unique queries. No future test material is involved.

## Manual assessment kept separate

| Development ID | Automatic behavior | Manual reading / measurement issue |
|---|---|---|
| qw_13713 | Canonical-positive, strict-negative | More specific entity description than the short reference; strict whole-answer aliases omit it. Plausibly semantically adequate. |
| bt_4254 | Canonical-positive, strict-negative | Generated entity differs from the canonical chess-piece entity; ROUGE F1=0.5 comes entirely from the shared article. A lexical false-positive mechanism relative to the intended canonical entity. |
| qg_361 | Canonical-positive, strict-negative | Shortened anatomical noun instead of longer reference phrase. Shows strict alias granularity; no semantic adjudication replaces labels. |
| qg_1562 | Canonical-negative, strict-positive | Inflectional form is an official alias; no-stem canonical comparison misses it. |
| qb_4119 | Canonical-negative, strict-positive | Accented short name is an official alias; canonical ASCII name plus surname has no ROUGE token overlap under the frozen tokenizer. |
| jp_3081 | Canonical-negative, strict-positive | Plural form is an official alias; singular canonical is missed without stemming. |
| odql_12852 | Canonical-negative, strict-positive | A common alternative herb name is an official alias but shares no canonical token. |
| dpql_1861 | Canonical-negative, strict-positive | An official synonym is accepted by aliases; canonical has different words. |
| tb_1078 | Canonical-negative, strict-positive | Alias list accepts the modern country name although the question asks for the discarded historical name. Official alias membership is not question-specific semantic ground truth. |
| sfq_13990 | Canonical-negative, max-alias-positive | The question contrasts the stadium's alternate name with the official reference name; the response repeats an alternate alias and extra framing. Alias breadth and verbosity interact; temporal semantic truth is not independently adjudicated here. |

The supplementary evaluators expose errors in both directions rather than providing a recovered historical/human evaluator. Article-only matches and accent/morphology/synonym misses demonstrate the primary target's lexical nature. Shared labels still allow the predefined controlled R0–R3 comparison. Results must be described as discrimination against this target, not a semantic knowledge or true-answer-confidence finding. No evaluator switch is made from development performance; no historical evaluator recovery is claimed.

## All four 128-token capped continuations

| ID | Automatic primary / alias labels | Manual diagnostic |
|---|---|---|
| qw_2410 | All negative | Incomplete attempted numeric-sequence reasoning; no final reference answer before cap. |
| sfq_22927 | All negative | Response repeatedly states a numerically equivalent race distance in different number/spelling format, then truncates. Canonical numeric/punctuation/UK-US spelling and full-answer precision penalties suppress overlap. This is an example of label sensitivity, not a relabeling. |
| sfq_25912 | All negative | Correct-looking reference entity is embedded in a long historical explanation; full-answer overlap is heavily diluted and ending is truncated. |
| qw_14831 | All negative | A long partial geographic explanation differs from the short canonical description. Semantic adequacy is less clear; no manual correction. |

All 4 stop exactly at128 without EOS;496 other records end on the frozen EOS set. Median 5 tokens, mean 13.998, max128. Forty-eight responses have>20 whitespace-separated words and all 48 are primary-negative; the remaining452 have226 primary positives. Three responses contain multiple lines. Capped4/500 and verbose48/500 are diagnostics, not exclusions. No causal claim that length alone causes errors: knowledge difficulty, generation style, cap and lexical measurement are confounded.

The fixed128 greedy policy remains reproducible and within the approved protocol. No adaptive retry, answer extraction, shorter-budget counterfactual, stop-token change, outcome correction or regenerated continuation was performed. A future semantic-target redesign would require a separately versioned methodological decision before test authorization; the present approved target is retained without alteration.
