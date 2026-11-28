# Phase 4B — Stage B Variable and Transition Results

## Scope and execution

Stage B evaluated only the `variable` and `transition` Alibaba instance traces at 10% target load. Each trace used seeds 42, 43, and 44, and each configuration ran Random, Round Robin, and Greedy: 18 full-horizon episodes total. Each episode used a 5,400-second arrival horizon, 10 ms step, and 60,000 ms drain timeout. No Stage C workload, higher load, LAYA training, or external LLM API call was run.

The existing runner and policy logic were used without scientific or simulator changes. The runner's optional logging does not disable the high-frequency time-series stream; therefore the complete existing instrumentation was retained. Round Robin continues to cycle only among Edge 1–4; it does not select Local.

Trace configuration at 10% target load:

| Trace | Service ID | Instance ID | κ at seed 42 |
|---|---|---|---:|
| Variable | `09fd7ac98745762ca7e7af5e53495ca8c0f2030c96b8f9a56815d584e9877250` | `ff55e4e5e15f8431b58881ce661644e8bd33453c55512745949268b48a5d0ca8` | 0.054579 |
| Transition | `a0862f9cef156c59b17e4d3ecfb3dba4dfcfbc4eb1113bac684fbe0c2e464716` | `4d83cef3a9e92170274c5f06bc0ca02e4f532b283fe05daeb8e98ea0f8989565` | 0.054663 |

Seed-specific schedule hashes, full seed bundles, trace metadata, and configuration are recorded in each run's `run_metadata.json` and `experiment_matrix.json`.

## Seed-level results

Response-time values below describe completed tasks only. `Miss` is deadline-missed tasks divided by arrived tasks. Throughput is completed tasks/minute divided by the 5,400-second arrival horizon. Queue-expiration counts are waiting tasks that expired; rejections and residuals were zero in all 18 episodes.

| Trace | Seed | Policy | Arrived | Completed | On time | Late | Expired waiting | Miss ratio | Mean response ms | P95 ms | P99 ms | Completed/min |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transition | 42 | Random | 10151 | 9346 | 2302 | 7044 | 805 | 0.77322 | 329.81 | 880.67 | 1206.10 | 103.84 |
| Transition | 42 | RoundRobin | 10151 | 10131 | 3109 | 7022 | 20 | 0.69372 | 263.35 | 522.39 | 625.77 | 112.57 |
| Transition | 42 | Greedy | 10151 | 10151 | 3170 | 6981 | 0 | 0.68772 | 263.71 | 504.96 | 625.37 | 112.79 |
| Transition | 43 | Random | 10305 | 9478 | 2472 | 7006 | 827 | 0.76012 | 326.24 | 881.63 | 1195.02 | 105.31 |
| Transition | 43 | RoundRobin | 10305 | 10276 | 3335 | 6941 | 29 | 0.67637 | 261.16 | 520.49 | 628.69 | 114.18 |
| Transition | 43 | Greedy | 10305 | 10305 | 3391 | 6914 | 0 | 0.67094 | 261.30 | 504.31 | 628.81 | 114.50 |
| Transition | 44 | Random | 10240 | 9439 | 2350 | 7089 | 801 | 0.77051 | 332.27 | 887.26 | 1188.29 | 104.88 |
| Transition | 44 | RoundRobin | 10240 | 10219 | 3216 | 7003 | 21 | 0.68594 | 261.32 | 522.84 | 630.33 | 113.54 |
| Transition | 44 | Greedy | 10240 | 10240 | 3302 | 6938 | 0 | 0.67754 | 261.63 | 504.56 | 631.22 | 113.78 |
| Variable | 42 | Random | 10515 | 9667 | 2377 | 7290 | 848 | 0.77394 | 329.21 | 875.11 | 1198.27 | 107.41 |
| Variable | 42 | RoundRobin | 10515 | 10490 | 3232 | 7258 | 25 | 0.69263 | 263.17 | 522.49 | 625.97 | 116.56 |
| Variable | 42 | Greedy | 10515 | 10514 | 3265 | 7249 | 1 | 0.68949 | 264.50 | 506.73 | 632.73 | 116.82 |
| Variable | 43 | Random | 10340 | 9562 | 2466 | 7096 | 778 | 0.76151 | 327.38 | 882.14 | 1188.99 | 106.24 |
| Variable | 43 | RoundRobin | 10340 | 10324 | 3343 | 6981 | 16 | 0.67669 | 260.95 | 520.62 | 629.54 | 114.71 |
| Variable | 43 | Greedy | 10340 | 10339 | 3382 | 6957 | 1 | 0.67292 | 261.31 | 504.24 | 627.75 | 114.88 |
| Variable | 44 | Random | 10215 | 9434 | 2370 | 7064 | 781 | 0.76799 | 331.11 | 887.00 | 1181.77 | 104.82 |
| Variable | 44 | RoundRobin | 10215 | 10195 | 3216 | 6979 | 20 | 0.68517 | 261.26 | 524.53 | 633.35 | 113.28 |
| Variable | 44 | Greedy | 10215 | 10214 | 3291 | 6923 | 1 | 0.67783 | 260.96 | 498.91 | 623.12 | 113.49 |

## Across-seed summary

Values are mean ± sample standard deviation, followed by the observed min–max across the three seeds. These small-sample summaries are descriptive; they are not confidence intervals or evidence of statistical significance. The full `phase4_seed_statistics.csv` gives mean, sample SD, min, and max for task counts, P50/P90/P95/P99, queue metrics, CPU utilization, and decision latency.

| Trace | Policy | Deadline miss ratio | Mean response ms | P95 response ms | P99 response ms | Completed/min | Waiting expirations | Summed mean waiting queue | Mean edge CPU utilization | Mean decision wall ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Variable | Random | 0.76781 ± 0.00622 [0.76151–0.77394] | 329.23 ± 1.87 [327.38–331.11] | 881.42 ± 5.97 [875.11–887.00] | 1,189.7 ± 8.27 [1,181.8–1,198.3] | 106.16 ± 1.30 [104.82–107.41] | 802.3 ± 39.6 [778–848] | 0.02025 ± 0.000752 [0.01956–0.02105] | 0.09261 ± 0.00202 [0.09040–0.09436] | 0.003369 ± 0.000484 [0.002813–0.003693] |
| Variable | Round Robin | 0.68483 ± 0.00797 [0.67669–0.69263] | 261.79 ± 1.20 [260.95–263.17] | 522.54 ± 1.96 [520.62–524.53] | 629.62 ± 3.69 [625.97–633.35] | 114.85 ± 1.64 [113.28–116.56] | 20.3 ± 4.51 [16–25] | 0.000571 ± 0.000066 [0.000497–0.000620] | 0.12279 ± 0.00228 [0.12086–0.12532] | 0.001271 ± 0.000066 [0.001208–0.001339] |
| Variable | Greedy | 0.68008 ± 0.00851 [0.67292–0.68949] | 262.26 ± 1.95 [260.96–264.50] | 503.29 ± 3.99 [498.91–506.73] | 627.86 ± 4.81 [623.12–632.73] | 115.06 ± 1.67 [113.49–116.82] | 1.0 ± 0 [1–1] | 0.000016 ± 0.000006 [0.000009–0.000020] | 0.12293 ± 0.00270 [0.12058–0.12589] | 0.004276 ± 0.000078 [0.004195–0.004351] |
| Transition | Random | 0.76795 ± 0.00692 [0.76012–0.77322] | 329.44 ± 3.03 [326.24–332.27] | 883.18 ± 3.56 [880.67–887.26] | 1,196.5 ± 8.99 [1,188.3–1,206.1] | 104.68 ± 0.75 [103.84–105.31] | 811.0 ± 14.0 [801–827] | 0.02034 ± 0.000420 [0.01986–0.02061] | 0.09111 ± 0.000836 [0.09041–0.09204] | 0.003538 ± 0.000195 [0.003378–0.003756] |
| Transition | Round Robin | 0.68534 ± 0.00869 [0.67637–0.69372] | 261.94 ± 1.22 [261.16–263.35] | 521.91 ± 1.25 [520.49–522.84] | 628.26 ± 2.31 [625.77–630.33] | 113.43 ± 0.81 [112.57–114.18] | 23.3 ± 4.93 [20–29] | 0.000759 ± 0.000146 [0.000598–0.000884] | 0.12131 ± 0.000358 [0.12109–0.12172] | 0.001301 ± 0.000059 [0.001235–0.001349] |
| Transition | Greedy | 0.67873 ± 0.00845 [0.67094–0.68772] | 262.21 ± 1.31 [261.30–263.71] | 504.61 ± 0.33 [504.31–504.96] | 628.46 ± 2.94 [625.37–631.22] | 113.69 ± 0.86 [112.79–114.50] | 0 ± 0 [0–0] | 0.0000048 ± 0.0000068 [0–0.0000126] | 0.12127 ± 0.000352 [0.12095–0.12165] | 0.004440 ± 0.000032 [0.004420–0.004477] |

## Comparison with Stage A stable trace

At 10% target load, the stable Stage A mean arrivals were 9,591.7 per run; Stage B means were 10,357 for variable and 10,232 for transition. The target load is calibrated per selected trace; equal target labels do not mean equal realized task counts. Stage B used different trace-specific κ values (0.054579 and 0.054663 at seed 42 versus stable κ 0.012406), as recorded in metadata. No common arrival schedule is expected across different trace scenarios.

Across the three scenarios, the descriptive pattern was similar: Random had higher completed-task response tails and more waiting expirations; Round Robin and Greedy completed nearly all arrivals and had lower response times. Greedy had slightly fewer deadline misses than Round Robin in the three-seed means, while Round Robin had lower measured policy-call wall time. These differences are observations from this simulator configuration and selected trace windows only. They do not establish general policy superiority. The 10% target label also does not imply low deadline pressure: deadline misses remained about 68% for Round Robin/Greedy and about 77% for Random. At stable seed 42, the generated median deadline was 112.4 ms, considerably below the policies' median completed response times; task deadlines and distributions were not adjusted.

The workload scenarios differ in time-series shape, but their three-seed aggregate metrics are close. The three seeds and one load level are insufficient to establish that transition or variability caused an outcome difference. Do not interpret the small numerical gaps between Round Robin and Greedy as statistically established effects.

## Validation and artifact integrity

The runner manifest records exactly six configurations and 18 unique algorithm runs, status `completed`. Post-run validation passed for all 18 episodes:

- Scheduled = arrived = task CSV row count.
- Completed = completed task CSV records = completed-task latency sample count.
- On-time + late completions = completed count.
- Arrived tasks partition into completion, waiting expiration, rejection, residual waiting, and residual in-service categories.
- Deadline-miss counts reconcile with late completions, waiting expirations, and overdue residual tasks.
- Each trace/seed has one schedule fingerprint shared across all three algorithms.
- Per-task attributes and Alibaba provenance have identical ordered record hashes across policies for each trace/seed.
- All runs have the same configured 5,400,000 ms arrival horizon, 60,000 ms drain timeout, and 10 ms timestep.
- Every episode has all five expected Phase 3 files. Task CSV contents, five resource rows, and time-series row count were checked; time-series rows equal actual simulated steps.
- Round Robin's attempted destinations are limited to Edge 1–4. Energy comparison fields are null/unavailable.

Machine-readable details are in `stage_b_validation.json`; schedule fingerprints and seed bundles are retained in the manifest and individual metadata. No run was missing, duplicated, or silently overwritten. Stage A files were not modified.

## Outputs and storage

Experiment directory:

```text
experiments/results/phase4/phase4-stage-b-variable-transition-10pct-20261124/phase4-baselines-20261124T074735.165925Z/
```

Contents include all 18 raw episode artifact directories, `experiment_matrix.json`, `stage_b_comparison.csv` (one row per run), `stage_b_validation.json`, and `phase4_seed_statistics.csv` (mean, sample SD, min, and max across seeds, by trace and policy). `plots/` contains seven SVG comparisons for deadline miss ratio, mean/P95 response time, completed throughput, queue length, edge CPU utilization, and decision wall latency. Latency distributions are completed-task-only; rejected, expired, and residual tasks are not assigned latencies. Energy remains unavailable; no energy-efficiency metric is reported.

Total bytes under the experiment directory: 829,638,643 (about 791 MiB). Disk free space after execution was about 107,058,462,720 bytes (about 99.7 GiB).

## Findings and limitations

- All 18 runs completed and passed the listed validations.
- Random had roughly 800 waiting expirations per run in variable/transition; Round Robin had about 20–23; Greedy had zero or one. No policy incurred queue-full rejection in these runs.
- Round Robin did not use Local, as required; its local CPU utilization was zero. Greedy used Local rarely. Random used Local and consequently had higher local busy time and response tails.
- High deadline-miss ratios are present across policies. These are simulator-generated task deadline outcomes, not Alibaba-provided deadlines.
- CPU utilization is busy simulated CPU time over the arrival horizon, not physical hardware utilization. Decision wall latency is host policy-call time, not task response time.
- Only three seeds, one target load, and two selected single-instance traces were evaluated. Results do not establish broad generalization or statistical superiority.
- The queue-wait mean is observation-weighted in the Stage B per-run CSV; resources with no queue-wait observations remain null in raw resource metrics, not zero-filled.

## Stage B status

Stage B is complete and its artifact validation passed. Stage C (40% load) has not been started. No dataset, model, algorithm, workload, or simulator parameters were changed during this stage.
