# Phase 4B Stage D — 70% Load Baseline Results

## Configuration and execution

Stage D evaluated the existing Random, Round Robin, and Greedy policies at a 0.70 target load on the stable, variable, and transition Alibaba instance traces. Each trace/load/seed configuration used seeds 42, 43, and 44, giving 9 paired schedules and 27 full-horizon policy runs. The runs used the established 10 ms timestep, 90-minute (5,400-second) arrival horizon, and existing drain configuration. Round Robin retained its Edge 1–4-only action cycle.

The run artifacts are in [`experiments/results/phase4/phase4-stage-d-all-traces-70pct-20261124/phase4-baselines-20261124T092932.354350Z/`](../../experiments/results/phase4/phase4-stage-d-all-traces-70pct-20261124/phase4-baselines-20261124T092932.354350Z/). The output includes `experiment_matrix.json`, per-policy episode artifacts, `stage_d_comparison.csv`, `stage_d_seed_statistics.csv`, `load_comparison_10_40_70.csv`, `stage_d_validation.json`, and 15 SVG plots. The run directory occupies 2,106,079,554 bytes (about 2,008.5 MiB). At the last disk check, the E: volume had 103,269,875,712 bytes free.

No simulator, workload, or policy code was changed. No training, external LLM calls, or Stage E runs were performed.

## Validation

All 27 runs completed. Automated post-run validation passed for:

- Exactly 27 unique policy runs across the expected 9 trace/load/seed configurations.
- Scheduled tasks = arrived tasks = task-level CSV rows; completed counts reconcile with completed rows and latency samples.
- On-time plus late completions equal completed tasks. Arrivals reconcile to completed, expired while waiting, rejected, residual waiting, and residual in-service categories; deadline misses reconcile with the lifecycle classifications.
- Matching schedule fingerprints and identical ordered task/provenance fingerprints across policies for every trace and seed; independent policy replay; consistent horizon, timestep, drain settings, and seed configuration.
- All five episode artifacts present, five resource rows per run, and time-series row count equal to actual simulated steps.
- Round Robin selected edge actions only. Energy remained unavailable/null.

Each episode recorded 540,070 simulated steps: 540,000 arrival-horizon steps plus 70 drain steps. No residual waiting or in-service tasks remained at termination. There were no queue-full rejections in stable or variable runs; one rejection occurred in transition/Random/seed 44. Waiting expirations were retained as their own outcome and were not counted as completed. All 15 SVG plots parsed as valid XML.

## Results across seeds

The table reports the mean across three seeds for each trace and policy. Response latency statistics use **completed tasks only** and are calculated from individual task response-time records. Throughput is completed tasks divided by the 90-minute arrival horizon. Queue length is the time-averaged sum of waiting-queue lengths across resources; queue wait is the observation-weighted mean waiting duration. These are distinct metrics. Edge CPU utilization is measured from busy time over the arrival horizon. Decision latency is wall-clock policy decision time, not simulated response time.

| Trace | Policy | Arrived | Completed | On time | Late | Expired waiting | Rejected | Deadline-miss ratio | Mean / P95 / P99 response (ms) | Completed/min | Mean queue length | Mean queue wait (ms) | Edge CPU util. | Decision latency (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | Random | 67,515 | 45,057 | 10,967 | 34,090 | 22,458 | 0 | 0.838 | 314 / 783 / 1,130 | 501 | 0.562 | 44.9 | 0.445 | 2.17 |
| Stable | Round Robin | 67,515 | 54,325 | 15,592 | 38,732 | 13,190 | 0 | 0.769 | 265 / 523 / 629 | 604 | 0.370 | 29.6 | 0.621 | 1.00 |
| Stable | Greedy | 67,515 | 62,798 | 17,193 | 45,605 | 4,717 | 0 | 0.745 | 291 / 624 / 1,037 | 698 | 0.185 | 0.661 | 3.68 |
| Variable | Random | 72,020 | 46,891 | 11,326 | 35,565 | 25,129 | 0 | 0.843 | 313 / 774 / 1,124 | 521 | 0.627 | 47.0 | 0.463 | 2.34 |
| Variable | Round Robin | 72,020 | 56,367 | 15,944 | 40,423 | 15,652 | 0 | 0.779 | 266 / 524 / 628 | 626 | 0.436 | 32.7 | 0.642 | 0.96 |
| Variable | Greedy | 72,020 | 65,568 | 17,600 | 47,969 | 6,451 | 0 | 0.756 | 293 / 628 / 1,039 | 729 | 0.243 | 18.2 | 0.685 | 3.67 |
| Transition | Random | 70,996 | 46,372 | 11,163 | 35,209 | 24,623 | 0.33 | 0.843 | 313 / 770 / 1,123 | 515 | 0.615 | 46.8 | 0.458 | 2.12 |
| Transition | Round Robin | 70,996 | 55,653 | 15,749 | 39,904 | 15,343 | 0 | 0.778 | 266 / 523 / 628 | 618 | 0.427 | 32.5 | 0.634 | 0.80 |
| Transition | Greedy | 70,996 | 64,594 | 17,321 | 47,273 | 6,402 | 0 | 0.756 | 293 / 626 / 1,038 | 718 | 0.241 | 18.3 | 0.676 | 2.78 |

Per-seed observations, sample standard deviations, and observed minima/maxima are in `stage_d_seed_statistics.csv`; the exact run-level values are in `stage_d_comparison.csv`. Three seeds are descriptive replication, not enough to support statistical-significance or broad superiority claims.

## Comparison with 10% and 40% stages

Across each trace/policy pairing, the deadline-miss ratio and waiting expirations rose as offered load increased from 10% to 40% to 70%. For example, on the stable trace, Random's mean deadline-miss ratio was 0.767, 0.806, and 0.838, while its mean waiting expirations were 683, 8,727, and 22,458. Round Robin's corresponding values were 0.685, 0.716, and 0.769, with 17, 2,811, and 13,190 expirations. Greedy's were 0.680, 0.697, and 0.745, with 0, 370, and 4,717 expirations. Variable and transition values follow the same overall direction; exact comparisons are in `load_comparison_10_40_70.csv`.

At 70%, Greedy completed more tasks and had fewer waiting expirations than the other policies in all three scenarios, while its completed-task mean and tail latency exceeded Round Robin's. This is not a complete service-quality ranking: rejected, expired, and completed-late tasks remain substantial, and completed-task latency is conditioned on completion. The results do not establish that Greedy is generally superior.

## Findings and interpretation

- **Congestion and lifecycle:** Waiting expirations are the dominant non-completion outcome at this load. Mean expirations across policies/seeds are about 13.5k stable, 15.7k variable, and 15.5k transition. No run ended with residual waiting or in-service tasks, so the configured drain completed the remaining work or the waiting tasks expired before the drain ended. Rejections were rare: only one task in the full 27-run matrix.
- **Policy comparison:** Greedy has the highest completed throughput and lowest waiting-queue occupancy/queue-wait mean in each trace, but much of its additional completion volume is late. Round Robin has lower completed-task mean and tail response latency than Greedy, but completes fewer tasks. Random has the lowest throughput and highest waiting expiration counts in these runs.
- **Local execution and tails:** Greedy did select local execution. Across its 27 runs, local execution averaged roughly 5,175 completed tasks per run, and local-resource P95 response time averaged about 1,195 ms, compared with edge-resource P95 values of roughly 381–619 ms. This is consistent with local completions contributing to Greedy's high overall tail, but this descriptive resource grouping does not establish a causal effect independently of task selection and routing.
- **Round Robin resource balance:** Its edge busy-time utilizations were not equal in the recorded runs; average per-edge arrival-horizon utilization ranged from about 0.545 to 0.706 across the stage. Its strict action cycle visits Edge 1–4, while the simulator's resources have different effective processing behavior, so equal action frequency does not imply equal utilization.
- **Scenario differences:** Variable and transition traces received more arrivals than stable at the same target-load setting and had higher queue statistics/expirations in several policy comparisons. Differences are descriptive and confounded with the realized schedules; three seeds do not establish a general trace-class effect.
- **Measurement scope:** Energy remains unavailable/null. CPU utilization is busy-time based, and decision wall latency is kept separate from simulated task latency. Queue occupancy is waiting-queue length, not CPU utilization; in-service work is separate.

The exact per-run CSV and plots should be used for any further interpretation. In particular, avoid interpreting a low completed-task latency without also examining deadlines, expirations, rejections, and throughput.

## Limitations and status

This stage covers one target load, three selected 90-minute instance traces, three seeds, and the existing simulator's synthetic task-attribute model. The source MCR is an external intensity signal; generated MEC tasks and their task attributes are simulator constructs. The limited replication does not justify inferential claims. The single transition/seed rejection is recorded as observed, not generalized. Energy is not modeled sufficiently to report. Stage D is complete and validated; Stage E (85%) has not been started.
