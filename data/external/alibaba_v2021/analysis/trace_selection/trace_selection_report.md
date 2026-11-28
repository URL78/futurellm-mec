# Alibaba v2021 service/instance trace selection study

## Executive summary

This read-only selection uses the existing instance-preserving candidate with SHA-256 `5e0643396f852f75aeaf755b09fdf1cff5bd6c561dc092604479728878ff5b0d`. It directly contains 202,893 providerRPC_MCR records for 40 services and 90 continuous 60-second buckets. We retained the original service/instance/value records; no rate aggregation, interpolation, task generation, or source modification was performed.

Three candidates pass explicit data-quality and activity screens. These are representative traces, not statistically independent samples of Alibaba traffic. Same-service correlations are reported as similarity evidence only; high correlation does not establish duplicated or additive rates.

- **Stable:** service `c4decced54cb5130ac4e59053d1dcfe0d2d0772f0f1a73acf86fb25ce9d80994`, instance `fc50e6cbb118062a1b6270d739d5eb5727f3183aeea6c3bea8e770a5ec17d64a`; median 143.317 calls/s, nonzero 100.0%, CV 0.039, robust spread 0.064, minute-60 window change 1.6% (persistence window 1.3%).
- **Variable:** service `09fd7ac98745762ca7e7af5e53495ca8c0f2030c96b8f9a56815d584e9877250`, instance `ff55e4e5e15f8431b58881ce661644e8bd33453c55512745949268b48a5d0ca8`; median 32.575 calls/s, nonzero 100.0%, CV 0.125, robust spread 0.319, minute-60 window change 17.3% (persistence window 18.0%).
- **Transition:** service `a0862f9cef156c59b17e4d3ecfb3dba4dfcfbc4eb1113bac684fbe0c2e464716`, instance `4d83cef3a9e92170274c5f06bc0ca02e4f532b283fe05daeb8e98ea0f8989565`; median 32.525 calls/s, nonzero 100.0%, CV 0.179, robust spread 0.442, minute-60 window change 40.6% (persistence window 18.9%).

**Recommendation:** use the Stable candidate as the primary controlled workload, the Variable candidate for robustness under continuing temporal variation, and the Transition candidate for change-adaptation experiments. Keep each as a separate instance signal. The transition candidate changes around minute 60 and partially reverses afterward while remaining above its earlier median; do not describe it as a permanent regime shift.

## 1. Verified inputs and coverage

- Analysis inputs verified: `instance_statistics.csv`, `service_statistics.csv`, `timestamp_quality.csv`, `workload_analysis_report.md`, `workload_analysis_summary.json`, and the five-column source candidate.
- Source schema: `timestamp,msname,msinstanceid,metric,value`; metric filtered to `providerRPC_MCR`.
- 2,273 service/instance series, 2,250 complete 90-bucket series, 23 partial series. Candidate has 40 services and 90 global timestamps at 60-second spacing.
- Missing instance timestamps remain missing. Correlations use pairwise actual overlap and require at least 60 shared timestamps; no imputation is applied.

## 2. Candidate screen and ranking

The screen requires 90/90 observations, at least 80% nonzero values overall, and median magnitude at or above **11.72 calls/s**, the Q25 of positive medians among complete instances with at least 80% nonzero values. This is a dataset-relative screening threshold, not an Alibaba threshold or scientific minimum.

- Stable pool: 1558 candidates, additionally `max/P95 <= 4`; score weights lower CV (0.45), lower robust spread (0.20), median magnitude (0.20), and lower average absolute same-service Spearman correlation (0.15).
- Variable pool: 1558 candidates, `max/P95 <= 3`; score weights robust P90-P10 spread divided by median (0.40), CV (0.25), magnitude (0.20), and same-service decorrelation preference (0.15). These criteria reduce selection on isolated maxima.
- Transition pool: 49 candidates; at least 80% nonzero in each of the 10-minute pre, post and persistence windows; positive window medians; at least 20% pre/post median change; same direction retained in minutes 70-79. Scoring weights change size (0.45), persistence (0.25), magnitude (0.15), and same-service decorrelation preference (0.15).

The full transparent ordering and component metrics for all 2,273 series are in `candidate_ranking.csv`. The selected instances are from distinct services to reduce obvious within-service redundancy. Score rank is a screening aid, not an optimality claim.

## 3. Selected candidates

- **Stable:** service `c4decced54cb5130ac4e59053d1dcfe0d2d0772f0f1a73acf86fb25ce9d80994`, instance `fc50e6cbb118062a1b6270d739d5eb5727f3183aeea6c3bea8e770a5ec17d64a`; median 143.317 calls/s, nonzero 100.0%, CV 0.039, robust spread 0.064, minute-60 window change 1.6% (persistence window 1.3%).
- **Variable:** service `09fd7ac98745762ca7e7af5e53495ca8c0f2030c96b8f9a56815d584e9877250`, instance `ff55e4e5e15f8431b58881ce661644e8bd33453c55512745949268b48a5d0ca8`; median 32.575 calls/s, nonzero 100.0%, CV 0.125, robust spread 0.319, minute-60 window change 17.3% (persistence window 18.0%).
- **Transition:** service `a0862f9cef156c59b17e4d3ecfb3dba4dfcfbc4eb1113bac684fbe0c2e464716`, instance `4d83cef3a9e92170274c5f06bc0ca02e4f532b283fe05daeb8e98ea0f8989565`; median 32.525 calls/s, nonzero 100.0%, CV 0.179, robust spread 0.442, minute-60 window change 40.6% (persistence window 18.9%).

- **Stable:** complete and active at every bucket; low CV and high magnitude; its max/P95 screen prevents a single extreme value from qualifying as “stable.” Suitable for baseline controlled-load comparisons. Its mean absolute same-service Spearman correlation is 0.751, with no peer at or above 0.9; this supports lower observed redundancy than the selected Transition stream, not statistical independence.
- **Variable:** complete and active throughout, with broad central quantile spread and no extreme max/P95 ratio. The time series changes over many buckets rather than relying on a lone peak. Useful to test response to changing load.
- **Transition:** complete and active in all pre/post/persistence windows; observed median rises from 32.858 calls/s (minutes 50-59) to 46.183 (minutes 60-69), then is 39.058 in minutes 70-79. This is a substantial but partially reversing transition, not evidence of a persistent step change.

IDs and exact statistics are in `selected_instances.csv`. Plot files in `plots/` show the actual source values.

## 4. Minute-60 change analysis

Minute labels are elapsed minute indices from timestamp 0. The contrast is fixed before looking at selected values: median over minutes 50-59 versus 60-69, then persistence over 70-79. Percent change is `(post_median-pre_median)/pre_median * 100`; only positive pre-window medians yield a defined percent. Qualification also requires at least 80% nonzero values in each window, preventing zero-to-positive cases from appearing as infinite or maximal percentage changes.

Highest-magnitude service summaries (the statistic is the median of per-instance percentage changes, **not a summed service rate**):
- `fac5eb7637c8b9aa9488bb0018efbb205c8260eb6040c64050b282ec8cd40d8e`: 90 instances; median instance-level pre/post change 38.2% across 14 valid instances; 14 met the sustained-transition screen.
- `a0862f9cef156c59b17e4d3ecfb3dba4dfcfbc4eb1113bac684fbe0c2e464716`: 33 instances; median instance-level pre/post change 37.4% across 33 valid instances; 33 met the sustained-transition screen.
- `88c1cc4c56839b2a87b3e4b1395669f8a73d6b36007e523be25a59c23424cae6`: 12 instances; median instance-level pre/post change -18.6% across 12 valid instances; 0 met the sustained-transition screen.
- `09fd7ac98745762ca7e7af5e53495ca8c0f2030c96b8f9a56815d584e9877250`: 4 instances; median instance-level pre/post change 18.3% across 4 valid instances; 0 met the sustained-transition screen.
- `e46b39a0fb057cdc5a4b07607c9ae5e5e634c53c6f8c0796aeb9f7f49fa5be12`: 13 instances; median instance-level pre/post change 17.6% across 13 valid instances; 2 met the sustained-transition screen.
- `ac9e6d1b042c85c535bde6989807e35e90f7c3dcf84d714ef682ceeae818f8ef`: 38 instances; median instance-level pre/post change 16.8% across 38 valid instances; 0 met the sustained-transition screen.
- `9cdad8935d7f774496ff09a22dd5075f34c0bbcea4bb491e2ce39a14cbe4f559`: 66 instances; median instance-level pre/post change 12.1% across 66 valid instances; 0 met the sustained-transition screen.
- `0696938ae3212896c34626b3816d92ca5b0bed0cfda981adc7710d5dae189b6e`: 326 instances; median instance-level pre/post change 11.0% across 326 valid instances; 0 met the sustained-transition screen.

The minute-60 comparison plot shows individual instance changes, grouped by service. At least one service exhibits coherent within-service direction across many instances; other services show increases or decreases. Instances in service `c6d07188...` that were zero before and positive after produce apparent zero-to-positive transitions, but many fail the active-window screen and are not used as selected transition traces.

The global adjacent-bucket comparison (see summary JSON) ranks minute 60 highest by median absolute symmetric change: 7.34%, versus 4.89% at minute 58 and 4.68% at minute 30. It uses each paired instance's symmetric percent difference `200*(new-old)/(|new|+|old|)`, defined for zero/nonzero pairs, only to compare timing and not as a rate. For the selected transition instance, adjacent five-minute block medians shift by 31.69% starting at minute 60. The hourly sampling grid shows a concentrated multi-minute change, but cannot establish whether the underlying production change was instantaneous or its cause.

**Evidence:** service `a0862f9c...` has 33/33 instances meeting the active-window transition screen, all increasing; service `fac5eb76...` has 14/90 meeting it, all increasing. The selected candidate rises across the minute-60 windows and partially reverses over the next ten minutes. Other transitions occur elsewhere in the trace; see `transition_analysis.csv` and the minute-60 comparison plot.

**Interpretations remain open:** a shared shift could reflect a common workload change, telemetry/aggregation behavior, or another production-system effect. This dataset slice alone cannot establish cause, anomaly, or event. Minute-level samples cannot resolve the exact within-minute transition time.

## 5. Same-service instance similarity

Calculated 207,475 same-service pairs with at least 60 overlapping timestamps; 206,537 pairs had both Pearson and Spearman coefficients defined. Pearson measures linear co-variation; Spearman measures rank-order co-variation. Constant overlap vectors have undefined correlations and are recorded as blank/NaN. Exact equality is checked row-for-row on shared timestamps. “Near-identical” is explicitly defined as Spearman >=0.999 and pair-normalized RMSE <=1%; this is a diagnostic threshold, not a semantic rule.

- Exact-equal pairs: 817; 816 have undefined Spearman correlation because the overlapping values are constant. Exact constant series are not evidence of duplicated positive traffic.
- Near-identical pairs under that rule: 1.
- Across defined pairs, median Pearson r=0.954 (P10 0.488, P90 0.992); median Spearman rho=0.943 (P10 0.402, P90 0.984). 125,511 (60.8%) have |rho| >= 0.9.
- Selected-stream same-service similarity: Stable mean |rho|=0.751 with 0 peers >=0.9; Variable 0.812 with 0 such peers; Transition 0.967 with 32 such peers. The transition service has a coherent change across its instances, but those instances are not independent replications; use only the selected instance stream.
- Detailed pair values, overlap counts and normalized errors: `same_service_correlations.csv`.
- The heatmap is for the service with the largest count of complete, active instances above the data-relative magnitude floor; instance order is deterministic and mapped by the CSV IDs. Similarity means similar temporal pattern only. It does not prove duplicated measurement, independent arrivals, or additivity.

## 6. Visualization inventory

- `plots/stable_candidate.png`
- `plots/variable_candidate.png`
- `plots/transition_candidate.png`
- `plots/transition_candidate_context.png`
- `plots/minute60_change_by_service.png` (one point per eligible instance, no service sum)
- `plots/same_service_correlation_heatmap.png`

All time-series plots use source observations with axes in elapsed minutes and calls/second. Any comparison statistic across instances is explicitly identified as descriptive.

## 7. Limitations and use recommendation

The 90-minute, one-minute sampled window is too short to claim general workload representativeness or identify sub-minute bursts. Candidate selection is post hoc on this same data and is not a held-out evaluation. Same-service streams can be highly correlated; report the chosen instance IDs and avoid treating siblings as independent replications. Service/instance values remain original observed measurements; this report makes no aggregation claim and does not convert RPCs into MEC tasks.

Use Stable for initial controlled experiments, Variable for robustness, and Transition for adaptation-to-change tests. Keep these three as separate trace configurations. For stronger claims, validate selection on additional contiguous windows/shards and pre-register the transition rule before evaluation. Calibrate any mapping from calls/s to simulated task intensity separately; these candidates do not provide task CPU demand, payload, deadline, or priority.
