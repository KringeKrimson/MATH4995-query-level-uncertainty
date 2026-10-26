# Qwen prospective reservation v1

26 October 2026. **PASS: exactly100 development +2,000 sealed test, no model answers or correctness outcomes inspected.** Metadata-only [manifest](cohort_manifest_v1.json); [reservation receipt](evidence/reservation.json); independent deterministic/partition/token-plan replay in [CPU validation](evidence/cpu_validation.json).

Pinned official source: `mandarjoshi/trivia_qa@0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`, `unfiltered.nocontext`. Both train and validation Parquet hashes/row counts match Phase2.2. Selection is train-only. The historical authors' source inventory and exact exposure union rehash to the frozen receipts; debug20, GSM8K first20 (covering the10-example smoke), debug32, prompt examples and all3,000 Phi research questions are excluded. Phase4A's four public/synthetic tokenizer fixtures are also excluded.

## Filtering counts

| Stage | Remaining train representatives/rows |
|---|---:|
| Source rows | 87,622 |
| Metadata eligible | 87,622 |
| After conflicting-ID quarantine | 87,622 |
| Exact-text representatives | 87,378 |
| Qwen tokenizer/context/suffix/offset eligible | 87,378 |
| After historical-exposure component exclusion | 86,541 |
| After debug32 component exclusion | 86,539 |
| After all Phi3000 component exclusion | 83,461 |
| After additional public CPU-fixture component exclusion | 83,461 |
| One representative per clean component | **81,547** |
| Reserved development / test | **100 /2,000** |

No Qwen eligibility failures occurred. Phi's earlier tokenizer-specific stage rejected two representatives; Qwen admits them under its **predeclared** native six-position rule, hence the clean pool is two larger than subtracting3,000 from the old Phi-eligible84,545 pool. This is a tokenizer eligibility difference, not a change in source, threshold, seed or sample size chosen from outcomes.

## Duplicate/exposure control

Rebuilt the full pinned113,553-text universe, including ineligible bridge nodes and historical exposures. Exact source-ID/text unions and the frozen word-set Jaccard≥0.8 **and** canonical character-length ratio≥0.8, or character-5gram Jaccard≥0.85 rules are unchanged; strings shorter than five use exact matches only. No approximate retrieval is substituted. The old component-mapping digest and3,733 word/819 character edges reproduce exactly.

The two new synthetic fixture texts are appended as additional graph nodes; a complete extended duplicate pass adds **zero edges**. Historical component roots therefore remain unchanged. Whole components touching each exposure group are quarantined, then one deterministic source-ID/question-order representative is retained per clean component. All source and exposure file hashes are in the manifest. Raw question bytes and official canonical/alias metadata remain unchanged.

| Intersection | IDs | Canonical hashes | Components |
|---|---:|---:|---:|
| Development vs test | 0 | 0 | 0 |
| Reserved vs historical exposure inventory | 0 | 0 | 0 |
| Reserved vs debug32 | 0 | 0 | 0 |
| Reserved vs all Phi3000 | 0 | 0 | 0 |
| Reserved vs additional public CPU fixtures | 0 | 0 | 0 |

The independent verifier replays the predeclared ordering over private metadata for all81,547 eligible components and reproduces all2,100 assignments, checks unique IDs/hashes/components, repeats historical/debug/Phi intersections and recomputes every reserved prompt/token plan. This complements the full graph reconstruction and source hash checks in the reservation script. No outcome/difficulty balancing or post-selection substitutions were made. Question-source counts and length quantiles for eligible versus selected pools are retained descriptively in the manifest; they do not alter selection or establish universal population representativeness.

## Reservation and storage

Seed: **`MATH4995-QWEN-R0R2-v1-2026-10-26`**. Sort eligible representatives by SHA256(seed+colon+canonical-question SHA256), then source ID; first100 are permanently development-only, next2,000 are test. Assignments cannot be altered after results. No reference partition or fitted temperature is needed for R0/R2.

Private local root: `outputs/qwen-cohort-v1/`, directory0700; development and sealed test JSONL files0600, with exact partition hashes in the manifest. The test file contains public source questions/gold metadata, **no generated answers/scores/correctness outcomes**. Reservation is procedural confidentiality of the new experiment, not secrecy of public TriviaQA. The independent audit reads test INPUT metadata/tokenization only, as authorized; it does not access any test model outcomes.

A dedicated RSA3072 private key lives at `outputs/qwen-cohort-v1/keys/private_key_v1.pem`,0600, parent0700. Only its public key enters Git. No production private-key bytes are opened by CPU tests or exported to Kaggle. Synthetic encryption round trips use a separate temporary test key. Development input packaging contains only the100 development rows and committed source, never the2,000 test payload or private key.

No text-based deduplication scheme can guarantee semantic independence or absence from model pretraining. Future query bootstrap inference retains that limitation.
