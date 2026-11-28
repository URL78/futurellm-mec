# Phase 4B Stage E — 85% Load Stress Results

## Configuration and artifacts

Stage E ran the existing Random, Round Robin, and Greedy policies on stable, variable, and transition Alibaba instance traces at target load 0.85, using seeds 42 and 43. This is 6 trace/load/seed schedules and 18 policy episodes. The paired Phase 4 runner generated one schedule per trace/seed and replayed it through independent policy environments. Round Robin retained its Edge 1–4-only action cycle.

The experiment directory is [`experiments/results/phase4/phase4-stage-e-all-traces-85pct-20261124/phase4-baselines-20261124T100942.683118Z/`](../../experiments/results/phase4/phase4-stage-e-all-traces-85pct-20261124/phase4-baselines-20261124T100942.683118Z/). It contains the runner manifest and raw episode artifacts, plus `stage_e_validation.json`, `stage_e_comparison.csv`, `stage_e_seed_statistics.csv`, `stage_e_load_comparison_10_40_70_85.csv`, and 15 SVG comparison plots.

The output uses 1,541,827,278 bytes (about 1.44 GiB). The E: volume had 101,727,821,824 bytes free after the run. Stage E used the existing 5,400,000 ms arrival horizon, 10 ms timestep, and 60,000 ms drain timeout. No policy, simulator, task, or workload assumptions were changed; no training or external LLM calls were made.

## Validation

All 18 runs passed the post-run checks:

- Manifest contains exactly the requested six configurations and 18 unique policy runs.
- Scheduled = arrived = task rows; completed = completed task rows = completed-task latency samples.
- Task-level outcome labels reconcile with summary counts. On-time plus late equals completed; arrivals partition into completed, expired while waiting, rejected, residual waiting, and residual in-service. Deadline misses reconcile with late completions, waiting expirations, and overdue residuals.
- Schedule SHA-256 and ordered task-attribute/provenance fingerprints match across all three policies for each trace and seed. Metadata confirms the same horizon, timestep, drain timeout, load, and environment seed.
- All five episode artifacts exist; each time-series row count equals the recorded simulated step count; five resource rows are present; CPU utilization is busy-time based and within [0,1]. Round Robin attempted only edge actions. Energy is null/unavailable.

The runs recorded 540,014–540,084 steps, including the 5,400,000 ms arrival horizon and short drain. No run reached the drain timeout; all ended with zero residual waiting and zero residual in-service tasks. The three queue-full rejections were retained: two in Variable/Random (one per seed) and one in Transition/Random/seed 42. No runs or results were dropped.

## Per-seed results

Latency columns below are from **completed tasks only**; response times of expired, rejected, or residual tasks are not fabricated. Throughput is completions per minute of the 90-minute arrival horizon. Queue length is the time-weighted sum of waiting-queue lengths across resources, not active work or CPU utilization.

| Trace | Seed | Policy | Arrived | Completed | On time | Late | Expired waiting | Rejected | Deadline miss ratio | Completed P95 (ms) | Completed/min |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | 42 | Random | 82,346 | 51,294 | 12,217 | 39,077 | 31,052 | 0 | 0.852 | 757.2 | 569.9 |
| Stable | 43 | Random | 82,022 | 51,369 | 12,349 | 39,020 | 30,653 | 0 | 0.849 | 755.6 | 570.8 |
| Stable | 42 | Round Robin | 82,346 | 61,221 | 16,748 | 44,473 | 21,125 | 0 | 0.797 | 524.6 | 680.2 |
| Stable | 43 | Round Robin | 82,022 | 61,308 | 16,930 | 44,378 | 20,714 | 0 | 0.794 | 524.8 | 681.2 |
| Stable | 42 | Greedy | 82,346 | 72,297 | 18,380 | 53,917 | 10,049 | 0 | 0.777 | 640.8 | 803.3 |
| Stable | 43 | Greedy | 82,022 | 72,240 | 18,713 | 53,527 | 9,782 | 0 | 0.772 | 635.9 | 802.7 |
| Variable | 42 | Random | 87,669 | 53,050 | 12,617 | 40,433 | 34,618 | 1 | 0.856 | 753.6 | 589.4 |
| Variable | 43 | Random | 87,203 | 53,067 | 12,610 | 40,457 | 34,135 | 1 | 0.855 | 744.6 | 589.6 |
| Variable | 42 | Round Robin | 87,669 | 63,272 | 17,144 | 46,128 | 24,397 | 0 | 0.804 | 524.3 | 703.0 |
| Variable | 43 | Round Robin | 87,203 | 63,176 | 17,108 | 46,068 | 24,027 | 0 | 0.804 | 523.8 | 702.0 |
| Variable | 42 | Greedy | 87,669 | 74,716 | 18,456 | 56,260 | 12,953 | 0 | 0.789 | 643.8 | 830.2 |
| Variable | 43 | Greedy | 87,203 | 74,685 | 18,671 | 56,014 | 12,518 | 0 | 0.786 | 644.3 | 829.8 |
| Transition | 42 | Random | 85,943 | 52,224 | 12,315 | 39,909 | 33,718 | 1 | 0.857 | 752.6 | 580.3 |
| Transition | 43 | Random | 86,632 | 52,679 | 12,569 | 40,110 | 33,953 | 0 | 0.855 | 748.7 | 585.3 |
| Transition | 42 | Round Robin | 85,943 | 62,220 | 16,770 | 45,450 | 23,723 | 0 | 0.805 | 524.5 | 691.3 |
| Transition | 43 | Round Robin | 86,632 | 62,708 | 17,097 | 45,611 | 23,924 | 0 | 0.803 | 523.0 | 696.8 |
| Transition | 42 | Greedy | 85,943 | 73,375 | 18,254 | 55,121 | 12,568 | 0 | 0.788 | 635.6 | 815.3 |
| Transition | 43 | Greedy | 86,632 | 73,794 | 18,704 | 55,090 | 12,838 | 0 | 0.784 | 642.3 | 819.9 |

The CSV contains the remaining per-run measures, including mean/P50/P90/P99 response time, queue length, queue wait, CPU busy-time utilization, decision latency, step counts, seeds, and schedule hashes. `stage_e_seed_statistics.csv` reports mean, sample standard deviation, and observed min/max for each trace/policy metric (n=2). These two seeds support descriptive replication only; they do not support statistical-significance claims.

## 85% descriptive summary

Across all 18 runs there were 1,535,445 arrivals, 1,128,695 completions, 406,747 waiting expirations, 3 rejections, and no residual tasks. On-time and late completion counts, deadline misses, and throughput are preserved per episode in the comparison CSV. Waiting expiration is a distinct outcome; rejection is not automatically counted as a deadline miss.

At 85%, Greedy completed more tasks and had fewer waiting expirations than Round Robin or Random for every trace/seed pair. Greedy’s completed-task P95 latency was nevertheless higher than Round Robin’s, and its completed tasks were predominantly late. Lower latency among completed tasks must therefore not be read as better overall performance without the completion and loss outcomes.

Queue behavior stayed bounded in the recorded horizon. The maximum observed sum of waiting tasks across the five resources was 10; average queue length from the first to second half of the arrival horizon rose by about 0.18 tasks for each policy when pooled across its six runs. Waiting queues did not grow without bound in these finite simulations. This should be interpreted with the substantial expiration counts: expiration removes waiting tasks and limits queue accumulation, so bounded queue size does not mean the offered workload was fully served. The average in-service count was about 2.75 for Random, 2.77 for Round Robin, and 3.70 for Greedy; the maximum observed in-service count was five.

Greedy continued to choose Local for some tasks. Across its six runs, local-resource P95 response averaged about 1,194 ms (range about 1,190–1,199 ms), while edge resources had shorter tails. This is consistent with local completions contributing to Greedy’s higher aggregate P95, but does not isolate a causal effect from task selection and routing. Round Robin’s mean edge utilization across the Stage E runs was uneven: approximately 0.692, 0.769, 0.623, and 0.729 for Edges 1–4. Cycling choices evenly does not equalize busy-time utilization when server capacities and service behavior differ.

## Comparison across 10%, 40%, 70%, and 85%

The following stable-trace values are seed means. The full 36 trace/policy/load combinations and sample dispersions are in `stage_e_load_comparison_10_40_70_85.csv`.

| Policy | Load | Deadline-miss ratio | Expired waiting | Completed/min |
|---|---:|---:|---:|---:|
| Random | 10% | 0.767 | 683 | 99.0 |
| Random | 40% | 0.806 | 8,727 | 330.9 |
| Random | 70% | 0.838 | 22,458 | 500.6 |
| Random | 85% | 0.851 | 30,853 | 570.4 |
| Round Robin | 10% | 0.685 | 17 | 106.4 |
| Round Robin | 40% | 0.716 | 2,811 | 396.7 |
| Round Robin | 70% | 0.769 | 13,190 | 603.6 |
| Round Robin | 85% | 0.795 | 20,920 | 680.7 |
| Greedy | 10% | 0.680 | 0 | 106.6 |
| Greedy | 40% | 0.697 | 370 | 423.8 |
| Greedy | 70% | 0.745 | 4,717 | 697.8 |
| Greedy | 85% | 0.774 | 9,916 | 803.0 |

The stable trend is shared qualitatively by the variable and transition scenarios: increasing target load coincides with more waiting expirations and higher deadline-miss ratios, while completed throughput also increases. These configurations use load-specific schedules, so this is not a comparison of identical task streams across load levels. The 85% setting is a stress condition; its target is not a guarantee that every interval remains below practical simulator capacity. Variable and transition produced more arrivals than stable under the same target label, reflecting their different trace rates and calibration. With two seeds at 85%, scenario differences remain descriptive.

## Overload assessment, anomalies, and limitations

- **Overload outcomes:** Waiting expirations are substantial for every policy (about 9.8k–34.6k per run depending on trace/policy). Only three queue-full rejections occurred. The simulator drained all remaining work within its unchanged timeout; no residuals or drain timeouts occurred.
- **Backlog:** The sampled waiting queues showed a small first-half/second-half increase and a maximum aggregate waiting occupancy of 10, rather than sustained unbounded growth. This is bounded by the existing queue/deadline behavior; many tasks expired before service, so completed throughput is below arrivals.
- **Policy comparison:** Greedy’s completion advantage persisted, paired with higher completed-task tail latency than Round Robin and many late completions. Random had the lowest completion throughput and largest waiting-expiration counts. These are observations from the existing implementations, not general policy rankings.
- **Local and edge use:** Greedy’s slower local execution contributes to its observed tail pattern. Round Robin’s edge busy time is uneven despite its fixed Edge 1–4 cycle. CPU utilization is busy-time based; queue length and queue waiting duration are reported separately.
- **Measurement limits:** Latency distributions condition on completed tasks. Energy remains unavailable/null. Alibaba MCR supplies workload intensity; individual MEC tasks and their attributes remain simulated. The trace and calibration do not imply RPC-to-MEC-task equivalence.
- **Stage scope:** Only 85%, the three selected traces, and seeds 42/43 were run. Two seeds are insufficient for inference. Three isolated queue-full rejections are reported as observed; no parameter changes or result exclusions were made.

Stage E is complete and validated. No LAYA training or additional experiment stage has been started.
