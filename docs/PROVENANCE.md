# Provenance and permissions

| Material | Provenance and status |
|---|---|
| Authors' IC implementation, release evaluation and upstream README/figures | [Chen et al. source at the preserved pin](https://github.com/tigerchen52/query_level_uncertainty/tree/5c15b32a6f9f36688098d0a749cb68bad11e9f23). Retain [the original MIT notice](../upstream/LICENSE). Bundled datasets and third-party material require a separate rights check. |
| Capstone code, protocols, derived figures and report | Sushobhan Rai, HKUST MATH4995. Cite using [`CITATION.cff`](../CITATION.cff). The author has yet to choose terms for releasing original capstone material. |
| Authors' released score arrays and labels | [Pinned artifact release](https://huggingface.co/datasets/Lihuchen/query-level-uncertainty/tree/450e7712dd880b165a0de4e20d8bb5476d28e4d2). The accessible release metadata did not establish a redistribution grant for the bundled benchmark text or arrays. Link to the release and verify dataset and artifact rights separately before including copies. |
| TriviaQA | Official `mandarjoshi/trivia_qa` revision `0f7faf33a3908546c6fd5b73a660e0f8ff173c2f`, `unfiltered.nocontext`. The [pinned card](https://huggingface.co/datasets/mandarjoshi/trivia_qa/blob/0f7faf33a3908546c6fd5b73a660e0f8ff173c2f/README.md) records the original data notice and no blanket redistribution license for source questions/evidence. Some debugging records and auditor excerpts contain question/answer text. Keep the full archive private until reviewed. |
| GSM8K | The early dry run uses a small sample from OpenAI GSM8K and matching rows from the authors' released scores. Retain the [GSM8K license and attribution](https://github.com/openai/grade-school-math/blob/master/LICENSE) in any distribution containing those samples and verify the score artifacts separately. |
| Model snapshots | Phi-3-mini-4k-instruct is marked MIT on its [model card](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct). See the [pinned model license](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct/blob/f39ac1d28e925b323eae81227eaba4464caced4e/LICENSE). Qwen2.5-3B-Instruct uses the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE), which provides for noncommercial research under its terms. The repository stores revision pins and uses local model downloads. |
| Raw research captures | Encrypted captures, keys, per-query generated answers and tensors remain outside Git. The tracked aggregates and manifests describe them. Early pilot fixtures and reports have separate, narrower raw-text content. |
| NeurIPS style | The [official 2026 template](https://neurips.cc/Conferences/2026/CallForPapers) is fetched at build time and verified by hash. The course report cites the original research and generates its own figures from capstone aggregates. |

## Evidence hierarchy

- [Phase 3.3](../experiments/normalization/phi/held-out-report.md) and [Phase 4D](../experiments/normalization/qwen/held-out-report.md) are authoritative for held-out inference and the frozen primary AUROC contrasts.
- [Phase 4A](../archive/normalization/mechanistic-followup/MECHANISTIC_FINDINGS.md) analyzes previously unsealed Phi results. [Phase 5](../experiments/threshold-stability/findings.md) analyzes previously unsealed Phi and Qwen scores. Keep these classifications when citing plots or numbers.
- [Published-score and code audit](AUDIT_AND_LITERATURE.md) covers the released upstream artifacts and their differences from the paper. The archived README presents the authors' work.
- Cohort manifests, protocol locks, audit JSON and aggregate CSVs are evidence worth keeping with the methods. Local caches, decrypted archives, cloud credentials and course identifiers belong in protected storage.

The [release checklist](../PUBLIC_RELEASE_CHECKLIST.md) distinguishes the private examination repository from a future allow-listed export. Public availability of an upstream file and permission to redistribute that file are separate questions.
