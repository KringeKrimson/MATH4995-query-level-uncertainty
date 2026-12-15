# Readout normalization

Each prospective study held the generated answers, labels, selected states, final returned layer and locality weights fixed within its model. R0 reads saved states directly. R2 applies the model's pretrained final RMSNorm to each selected nonfinal state before using the same readout. Both runs used one T4 in FP16. Common readout statistics used float32 and float64 aggregation. See the [held-out comparison](../../results/normalization/study_comparison.csv) for the frozen weighted-AUROC effects.

| Model | Protocol and lock | Report and validation |
|---|---|---|
| Phi | [Methods](phi/methods.md), [protocol](phi/protocol_v1.json), [cohort](phi/cohort_manifest_v1.json), [analysis lock](phi/code_analysis_lock_v1.json) | [Held-out report](phi/held-out-report.md), [verification](../../results/normalization/phi/final_package_validation.json) |
| Qwen | [Methods](qwen/methods.md), [protocol](qwen/protocol_v1.json), [cohort](qwen/cohort_manifest_v1.json), [analysis lock](qwen/analysis_lock_v1.json) | [Held-out report](qwen/held-out-report.md), [verification](../../results/normalization/qwen/final_validation.json) |

The local CPU adapters live in [the Python package](../../src/ic_research/normalization/). The methods and locks preserve the original bytes and historical references. The [archive](../../archive/README.md) provides the exact original path layout, and the [notebook guide](../../notebooks/README.md) links each capture recipe. The [historical development records](../../archive/normalization/) are grouped by model.
