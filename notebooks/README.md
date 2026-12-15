# Frozen execution notebooks

| Study | Notebooks |
|---|---|
| Reproduction smoke | [Colab fallback](reproduction/MATH4995_phase1_smoke.ipynb), [Kaggle dual-mode](reproduction/MATH4995_kaggle_dual_smoke.ipynb), [Kaggle bundled execution](reproduction/MATH4995_kaggle_bundled_smoke.ipynb) |
| TriviaQA pilots | [20-query pilot](pilots/MATH4995_kaggle_triviaqa_pilot.ipynb), [32-query debugging run](pilots/MATH4995_kaggle_debug32_v2.ipynb) |
| Phi normalization | [Reference](normalization/phi/MATH4995_kaggle_reference500_v1.ipynb), [development](normalization/phi/MATH4995_kaggle_development500_v1.ipynb), [original sealed test](normalization/phi/MATH4995_kaggle_test2000_sealed_v1.ipynb), [executed recovery](normalization/phi/MATH4995_kaggle_test2000_recovery_v1.1.ipynb) |
| Qwen normalization | [Development](normalization/qwen/MATH4995_kaggle_qwen_development100_v1.ipynb), [sealed test template](normalization/qwen/MATH4995_kaggle_qwen_test2000_sealed_PREPARED_v1.ipynb) |

These are immutable notebook records. They retain the source archives, commit guards, relative paths and launch flags used in the original jobs. The [recovery tool](../archive/README.md#historical-material-and-exact-path-recovery) restores the path layout and the [path map](../archive/PATHS.tsv) identifies each original notebook location. The [experiment index](../experiments/normalization/README.md) links the executed held-out receipts. Original datasets and credentials remain subject to their own access requirements.
