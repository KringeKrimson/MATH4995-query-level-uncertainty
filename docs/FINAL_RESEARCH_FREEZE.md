# Final research freeze

**Approved 12 December 2026, Hong Kong time.** Recommendation A closes the experimental phase. The next milestone is approval of the [report architecture](FINAL_REPORT_ARCHITECTURE.md). The [claim matrix](CLAIM_EVIDENCE_MATRIX.md) records evidence grades and source locations. The [revision plan](REPORT_REVISION_PLAN.md) applies them to the existing draft.

## Snapshot and custody

- **Experimental snapshot** — commit `7cb1b20` on `codex/final-research-freeze`, based on `4e3a2e56661f3515b964b1d43c846b63c968313f`. The seven previously untracked analysis modules now live in [capstone/portfolio_b](../capstone/portfolio_b/). Their bytes match all seven execution-receipt digests.
- The [frozen specification](../capstone/portfolio_b/PORTFOLIO_B_IMPLEMENTATION_SPEC.md) is a byte-for-byte copy of the original workspace file. Its SHA-256 is `323b6da7bfa7bd9bfdb7092fa358c10ae842facc5cf75026fbc33fc209147257`. Relative paths inside that handoff refer to its original workspace location. The [execution summary](../capstone/portfolio_b/evidence/EXECUTION_SUMMARY.md) records actual completion.
- The archive contains 12 aggregate CSVs, six vector figures and their six PNG counterparts, the aggregate execution summary, and ten JSON receipts including the initial gate attempt. All 33 result files named in the final receipt matched its hashes. The receipt and the initial attempt were copied byte for byte separately. The original run and verification directories remain in protected local storage. [Final receipt](../capstone/portfolio_b/evidence/execution_receipt.json) · [Initial gate](../capstone/portfolio_b/evidence/attempts/validation-initial.json) · [Replay comparison](../capstone/portfolio_b/evidence/reproducibility_check.json)
- The execution receipt pins the previously committed base, the exact analysis source hashes, the frozen handoff, the seeds, the software environment and a digest of the protected source ledger. The original run verified 8,470 files with no changes. Its recorded replay matched 24 aggregate tables/figure files byte for byte and six analytical receipts after excluding timing and protected-container digests. This freeze independently checked the archive and the ledger file digest, with no reread of the 8,470 source payloads or replay of the analytical stages. The original held-out source, locks, reports and data paths were preserved.
- The new commit contains aggregate outputs and code. Raw questions, answers, reference and alias strings from private captures, record-level IDs and scores, hidden states, bootstrap draws, exact label witnesses, decryption keys and the per-file protected source ledger remain under the existing custody rules. The [release checklist](../PUBLIC_RELEASE_CHECKLIST.md) still governs sharing.

### Reproducibility

Independent readers can check aggregate and code SHA-256 values against the archived receipt and verify the propositions below using the archived CSVs. A complete authorized replay requires the original workspace structure, the pinned upstream audit cache, the protected Phi and Qwen captures, and the held-out and development score tables. The archived specification is the verified copy to place at the workspace-level path expected by the unmodified runner if the original is unavailable. The [execution summary](../capstone/portfolio_b/evidence/EXECUTION_SUMMARY.md) records the historical command and environment.

The initial source gate identified Llama naive-average differences from accumulation order. The upstream two-axis mean and flattened audit mean differed by at most $2.22\times10^{-16}$ on individual scores and $5.97\times10^{-7}$ in AUROC. Both match published rounding and the audit path matches the unrounded anchor. No Portfolio B endpoint uses that naive-average control. The finalization restart corrected a NumPy provenance API call. Both recovery records remain part of the archive.

## Final scope and limits

| Work | Frozen status |
|---|---|
| Chen et al. release audit | Saved-score and code replay, with historical prompt, evaluator and cohort limitations. Phi–SciQ has 250 IC evaluation rows and a different conventional baseline cohort. |
| Original Phi and Qwen studies | Two prospectively reserved, disjoint 2,000-query TriviaQA test cohorts. The predeclared weighted-IC R2−R0 AUROC and paired intervals remain the primary endpoints. |
| Original supplementary and Phase 5 work | Predeclared descriptive diagnostics where specified, including Qwen intermediate and selection results. Subsequent Phi mechanisms, locality and policy analyses retain their post-hoc status. |
| Portfolio B | Retrospective CPU analysis of nine released model–task configurations and two capstone captures. Source validation, factorial ablation, pair accounting, six-cell certificate, exact label sensitivity and threshold-estimation uncertainty completed. Confirmatory status of the October results is unchanged. |
| December mathematical additions | Deterministic implications below, evaluated from frozen aggregates. These add explanation without new observations. |

The report should address lexical outcome validity, the unknown cause of archived exact ties, the sensitivity of results to model, prompt, suffix and benchmark configuration, and the pointwise exploratory intervals. The data support within-cohort readout contrasts and empirical policy comparisons. Causal architecture comparisons, semantic correctness, unseen-population behavior, block pruning, latency improvements and certified selective risk remain open.

The pre-Portfolio B Astra scientific audit and post-Portfolio B scientific review were inspected in the 12 December Codex thread *Audit MATH4995 Research Extensions* (`01a269c3-28b7-7420-8df3-cd6faac08cc6`). The former informed the methodological audit. The latter informed the contribution order, the two mathematical observations and the corrections to the report. Quantitative claims rely on the validated sources listed below and in the matrix.

## Proposition 1 · Lower bound on initially tied pair credit

Let $P$ denote the final-entry/final-token score and $I$ full weighted IC on **the same records, binary labels and positive–negative pair weights**. Both classes must be represented. For an eligible pair write $c_s=1,\frac12,0$ when the positive score under $s$ is above, tied with or below the negative score. $A(s)=\mathbb E[c_s]$, with the empirical expectation uniform across positive–negative pairs. Let $t_P=\Pr(c_P=\frac12)$, and let $w_P=\Pr(c_P=0)$.

The old win fraction is $A(P)-t_P/2$, so $w_P=1-A(P)-t_P/2$. Partition $A(I)-A(P)$ into the net contribution $G_{\rm tie}=\mathbb E[(c_I-c_P)\mathbf1\{c_P=\frac12\}]$ and the contribution from initially strict pairs. Initial wins can add at most zero per pair. Initial losses can add at most one. Therefore the strict-pair contribution is at most $w_P$, which gives
$$
  G_{\rm tie}\ \ge\ A(I)-A(P)-w_P
  \ =\ A(I)-1+t_P/2.
$$
Also $G_{\rm tie}\le t_P/2$. The lower bound can be negative and is then uninformative for a positive attribution. For a positive total gain, divide a positive lower bound by $A(I)-A(P)$ to obtain the minimum fraction of that **net AUROC gain**. Pair dependence, population assumptions and knowledge of the actual transitions are unnecessary for this accounting. Equality would require every initial strict loss to become a win and every initial strict win to stay a win. The bound does not assert that a scoring function can attain those conditions on these data.

| Archived configuration | $P$ ties / all positive–negative pairs | $A(I)-A(P)$ | Lower bound on $G_{\rm tie}$ | Minimum share of net gain |
|---|---:|---:|---:|---:|
| Llama–TriviaQA | 13,599,520 / 17,622,359 | +0.132910 | +0.072807 | 54.78% |
| Llama–GSM8K | 1,370,990 / 1,674,375 | +0.131485 | +0.066655 | 50.69% |
| Qwen-14B–GSM8K | 611,439 / 777,975 | +0.118367 | +0.061429 | 51.90% |

**Independent arithmetic check.** Read `n_positive`, `n_negative`, `auc` and `pn_tie_fraction` for cells `P`, `F` and `I` in the archived score table. With $N=n_+n_-$, recover integer tied count $T$ and doubled credit $H$ by rounding $Nt$ and $2NA$ to the nearest integer. Verify that $(H-T)/2$ is a nonnegative integer win count, that the implied loss count is nonnegative, and that reconstructed rates agree with the stored aggregates. Compute the lower bound both as a subtraction of the old loss count and via $A(I)-1+T/(2N)$ in rational arithmetic. The two forms agree exactly. For Llama–TriviaQA, the matched token-weighted final row $F$ ties three of 17,622,359 pairs. The upper bound on AUROC gain from breaking **those** ties is $3/(2\cdot17{,}622{,}359)\approx8.51\times10^{-8}$, compared with $A(I)-A(F)=+0.0362851$. These deductions concern exactly tied archived probability scores. The cause of the ties and the actual per-category gains remain unidentified by this bound. [Factorial scores](../capstone/portfolio_b/evidence/factorial_scores.csv) · [Factorial contrasts](../capstone/portfolio_b/evidence/factorial_contrasts.csv)

## Proposition 2 · Integrated empirical coverage and mean score shift

Let $I_{vi}\in[0,1]$ for readout $v\in\{0,2\}$ on the same $n>0$ evaluation queries. In each readout use the common numerical cutoff $t$, and define $C_v(t)=n^{-1}\sum_i\mathbf1\{I_{vi}\ge t\}$. For each $s\in[0,1]$, the set of thresholds in $[0,1]$ accepting $s$ has length $s$. Averaging the integrals and subtracting gives
$$
   \int_0^1 [C_2(t)-C_0(t)]\,dt
   = \bar I_2-\bar I_0
   = n^{-1}\sum_i(I_{2i}-I_{0i}).
$$
The identity is signed and holds with negative shifts, ties and endpoints. Changing the inequality convention affects at most finitely many thresholds and leaves the integral unchanged. If $I_{2i}\ge I_{0i}$ for each query, acceptance sets are nested at each common cutoff and the integrand is nonnegative. Correctness labels, independence and a calibrated probability interpretation play no role.

| Evaluation capture | Mean $I_0$ | Mean $I_2$ | Integrated coverage change | Coverage change at its R0 development cutoff for the 25% target |
|---|---:|---:|---:|---:|
| Phi | 0.45828984 | 0.58037642 | +0.12208658 | +13.95 percentage points |
| Qwen-3B | 0.19661352 | 0.25033561 | +0.05372209 | +32.05 percentage points |

**Independent arithmetic check.** Subtract the saved Phase 5 mean scores, then compare with Portfolio B `mean_delta` and with the sum of the signed mean contributions including the “Omitted remainder” row. The three routes agree within $10^{-15}$ for each model and use the same underlying captures. The saved minimum shifts are positive (+0.00253997 and +0.00034462) and both six-cell certificates cover all 2,000 queries, establishing nesting on these samples. At a single cutoff and under nesting, the difference is the fraction with $I_{0i}<t\le I_{2i}$. It measures crossings at that location. Qwen's smaller integrated change can therefore coexist with its larger observed increase at the 25% target. The integral is an area on coverage-by-threshold axes, separate from area under a risk–coverage curve. The results describe these cohorts and these scores. [Phase 5 score means](../capstone/phase5/evidence/calibration_screen.csv) · [Localization](../capstone/portfolio_b/evidence/localization.csv) · [Cell contributions](../capstone/portfolio_b/evidence/cell_contributions.csv) · [Threshold evidence](../capstone/portfolio_b/evidence/threshold_uncertainty.csv)

## Reopening rule

Reopen only if a documented mathematical, computational or methodological error invalidates a central result. First record the affected cohort, estimand, evidence, minimal correction and implications for the report. Preserve the frozen result and document any correction separately. New hypotheses, available compute, borderline intervals and a desire for broader coverage leave the freeze in force.
