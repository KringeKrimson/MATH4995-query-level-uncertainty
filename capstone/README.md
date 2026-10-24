# MATH4995 execution

Current research milestone: [Phase 3.1 actual reference500 GPU PASS](phase31/README.md). Exactly500 reserved unlabeled reference queries and20 chunks independently validated; actual reference temperatures are frozen by checksum. The [development500 workflow](phase31/DEVELOPMENT_EXECUTION_GUIDE.md) is prepared on CPU and **awaits separate execution approval**. No development inference or test2000 unsealing occurred. [Phase3 reservation/CPU implementation](phase3/README.md) remains the historical preparation record.

Primary execution environment: **Kaggle Notebooks**. The ten-question GSM8K dual-mode run has a [verified real GPU PASS](kaggle/GPU_SMOKE_REPORT_2026-10-23.md). Its [credential-free notebook](kaggle/MATH4995_kaggle_bundled_smoke.ipynb) and [bundled execution guide](kaggle/BUNDLED_EXECUTION.md) handle the current Kaggle Python image. The [original Kaggle setup guide](kaggle/KAGGLE_GUIDE.md) retains result inspection and recovery instructions.

The [original Colab notebook](colab/MATH4995_phase1_smoke.ipynb) remains unchanged as a fallback.

- [Confirmed research direction, source authority and study boundary](RESEARCH_DIRECTION_STATUS.md)
- [Kaggle validation and remaining manual checks](kaggle/VALIDATION_REPORT.md)
- [Original Phase 1.5 implementation report](PHASE15_REPORT.md)
- [Preserved October 14 expanded research plan](research/2026-10-14_RESEARCH_DIRECTIONS_EXPANDED.md)
- [Phase 2.1 evaluation audit and freeze proposal](phase21/README.md) — original CPU audit; subsequent D1/D2 decisions are approved in Phase 2.2.
- [Phase 2.2 approved debugging protocol and CPU capacity](phase22/APPROVED_PROTOCOL_v2.0.md) — D1/D2 implemented; fifteen CPU groups passed; 84,545 eligible train representatives. [Actual debug32 report](phase22/REPORT_v2.0.md): one saved Kaggle run independently audited PASS, primary accuracy 8/32; no research reservation or G.
- [Completed twenty-query Phi–TriviaQA pilot](triviaqa/PILOT_REPORT_2026-10-23.md) — one pretrained Kaggle run, independently audited; exploratory strict-label accuracy 6/20. [Frozen protocol](triviaqa/PROTOCOL.md).

Only the recorded smoke/debug/reference jobs have real GPU PASS evidence. Development/test inference and independently calibrated thresholds have not run. The prospective train-source study is not an exact Table1 reproduction.
