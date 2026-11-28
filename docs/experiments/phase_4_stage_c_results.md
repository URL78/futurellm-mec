# Phase 4B ? Stage C: 40% Load Baseline Results

## Scope and configuration

Stage C evaluated the stable, variable, and transition Alibaba v2021 instance traces at 40% target load. Each trace/load configuration used seeds 42, 43, and 44 and Random, Round Robin, and Greedy, for 27 full-horizon runs. Each episode used the established 5,400-second arrival horizon, 10 ms timestep, and 60,000 ms drain timeout. The existing paired Phase 4 runner and full instrumentation were used. No scientific assumptions or simulator/policy code were changed. Stage D (70% load), LAYA training, and external LLM calls were not run.

At seed 42, the recorded configuration was: stable ?=0.049622; variable ?=0.218318; transition ?=0.218654. The manifest and per-run metadata contain all exact ? values, service/instance IDs, workload/task/environment seed bundles, schedule fingerprints, software details, and run paths. Random policy seed is recorded in episode metadata. Round Robin retained its Edge 1?4-only cycle; it did not choose Local.

Preflight found about 107.9 GB free. Based on the prior stages and larger 40% task records, estimated output was approximately 1.5?1.7 GB. The actual Stage C directory is 1,681,830,676 bytes (about 1.57 GiB); free space after execution is about 105,376,309,248 bytes (about 98.1 GiB). The dedicated Stage C output root was absent before launch; Stage A and Stage B artifacts were not written or overwritten.

## Metric definitions

- Response-time distributions and their mean/percentiles use **completed tasks only**; percentile convention is NumPy linear (Hyndman?Fan Type 7). Expired, rejected, and residual tasks have no fabricated latency.
- Deadline-miss ratio is deadline-missed tasks divided by arrived tasks; rejected tasks are separate.
- Completed throughput is completed tasks divided by the 5,400-second arrival horizon, reported as tasks/minute. Drain time does not extend this primary denominator.
- **Waiting queue length** is distinct from queue waiting duration and active/in-service count. Each resource?s average waiting queue length is queue-area (queue count ? simulated time) divided by total observed simulated time; the comparison CSV sums the five resource averages. Maximum is the maximum sampled waiting-queue snapshot. The average includes observed drain steps, consistent with the collector.
- **Queue waiting duration** is reported separately. Per-task durations run from resource assignment to service start, or assignment to waiting expiration. The aggregate queue-wait mean is observation-count-weighted across resources; no-observation resources remain null, not zero. Residual waiting times are right-censored and excluded.
- CPU utilization is actual accumulated busy simulated CPU time divided by arrival-horizon time. The reported edge figure is the arithmetic mean across four edges; it is not queue occupancy or physical hardware utilization.
- Decision latency is host wall-clock time around policy calls, in milliseconds, separate from simulated task latency. Energy remains null/unavailable; no energy-efficiency claim is made.
- Across-seed SD is the **sample** standard deviation (n=3). Ranges are observed min?max, not confidence intervals.

## Stage C seed-level results

Each row is one run. The complete machine-readable per-run CSV also includes P50/P90, min/max response, all lifecycle categories, queue metrics, CPU utilization, decision latency, and schedule hash.

| Trace | Seed | Policy | Arrived | Completed | On time | Late | Expired waiting | Rejected | Residual W / S | Miss ratio | Mean RT ms | P95 ms | P99 ms | Completed/min |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | 42 | Random | 38426 | 29720 | 7444 | 22276 | 8706 | 0 | 0 / 0 | 0.80628 | 318.87 | 815.96 | 1133.65 | 330.22 |
| Stable | 42 | RoundRobin | 38426 | 35628 | 10823 | 24805 | 2798 | 0 | 0 / 0 | 0.71834 | 263.21 | 522.41 | 628.38 | 395.87 |
| Stable | 42 | Greedy | 38426 | 38053 | 11534 | 26519 | 373 | 0 | 0 / 0 | 0.69984 | 276.09 | 562.13 | 928.01 | 422.81 |
| Stable | 43 | Random | 38620 | 29812 | 7459 | 22353 | 8808 | 0 | 0 / 0 | 0.80686 | 318.49 | 831.86 | 1165.85 | 331.24 |
| Stable | 43 | RoundRobin | 38620 | 35733 | 11038 | 24695 | 2887 | 0 | 0 / 0 | 0.71419 | 261.84 | 519.87 | 624.42 | 397.03 |
| Stable | 43 | Greedy | 38620 | 38239 | 11772 | 26467 | 381 | 0 | 0 / 0 | 0.69518 | 274.68 | 562.06 | 912.88 | 424.88 |
| Stable | 44 | Random | 38490 | 29823 | 7455 | 22368 | 8667 | 0 | 0 / 0 | 0.80631 | 318.65 | 831.48 | 1149.94 | 331.37 |
| Stable | 44 | RoundRobin | 38490 | 35741 | 11007 | 24734 | 2749 | 0 | 0 / 0 | 0.71403 | 261.95 | 524.54 | 631.98 | 397.12 |
| Stable | 44 | Greedy | 38490 | 38135 | 11659 | 26476 | 355 | 0 | 0 / 0 | 0.69709 | 274.52 | 561.45 | 908.32 | 423.72 |
| Transition | 42 | Random | 40359 | 30760 | 7613 | 23147 | 9599 | 0 | 0 / 0 | 0.81137 | 318.17 | 814.40 | 1144.03 | 341.78 |
| Transition | 42 | RoundRobin | 40359 | 36820 | 11140 | 25680 | 3539 | 0 | 0 / 0 | 0.72398 | 263.73 | 521.21 | 626.52 | 409.11 |
| Transition | 42 | Greedy | 40359 | 39802 | 11957 | 27845 | 557 | 0 | 0 / 0 | 0.70373 | 278.78 | 573.84 | 931.43 | 442.24 |
| Transition | 43 | Random | 40147 | 30646 | 7738 | 22908 | 9501 | 0 | 0 / 0 | 0.80726 | 317.05 | 817.39 | 1161.42 | 340.51 |
| Transition | 43 | RoundRobin | 40147 | 36636 | 11250 | 25386 | 3511 | 0 | 0 / 0 | 0.71978 | 261.92 | 521.40 | 626.55 | 407.07 |
| Transition | 43 | Greedy | 40147 | 39494 | 11948 | 27546 | 653 | 0 | 0 / 0 | 0.70239 | 276.65 | 569.83 | 936.63 | 438.82 |
| Transition | 44 | Random | 40533 | 30858 | 7673 | 23185 | 9675 | 0 | 0 / 0 | 0.81070 | 318.40 | 823.08 | 1147.41 | 342.87 |
| Transition | 44 | RoundRobin | 40533 | 37062 | 11241 | 25821 | 3471 | 0 | 0 / 0 | 0.72267 | 262.67 | 524.09 | 629.61 | 411.80 |
| Transition | 44 | Greedy | 40533 | 39952 | 11932 | 28020 | 581 | 0 | 0 / 0 | 0.70562 | 277.46 | 568.34 | 945.62 | 443.91 |
| Variable | 42 | Random | 41025 | 31205 | 7781 | 23424 | 9820 | 0 | 0 / 0 | 0.81034 | 318.48 | 816.10 | 1143.75 | 346.72 |
| Variable | 42 | RoundRobin | 41025 | 37473 | 11290 | 26183 | 3552 | 0 | 0 / 0 | 0.72480 | 263.61 | 523.01 | 627.19 | 416.37 |
| Variable | 42 | Greedy | 41025 | 40426 | 12091 | 28335 | 599 | 0 | 0 / 0 | 0.70528 | 278.55 | 574.77 | 952.60 | 449.18 |
| Variable | 43 | Random | 41326 | 31456 | 7915 | 23541 | 9870 | 0 | 0 / 0 | 0.80847 | 316.84 | 822.06 | 1156.77 | 349.51 |
| Variable | 43 | RoundRobin | 41326 | 37693 | 11619 | 26074 | 3633 | 0 | 0 / 0 | 0.71885 | 261.86 | 521.36 | 626.75 | 418.81 |
| Variable | 43 | Greedy | 41326 | 40746 | 12336 | 28410 | 580 | 0 | 0 / 0 | 0.70150 | 276.53 | 567.31 | 931.35 | 452.73 |
| Variable | 44 | Random | 41363 | 31407 | 7782 | 23625 | 9956 | 0 | 0 / 0 | 0.81186 | 318.27 | 818.84 | 1146.85 | 348.97 |
| Variable | 44 | RoundRobin | 41363 | 37752 | 11448 | 26304 | 3611 | 0 | 0 / 0 | 0.72323 | 263.05 | 524.53 | 631.59 | 419.47 |
| Variable | 44 | Greedy | 41363 | 40791 | 12147 | 28644 | 572 | 0 | 0 / 0 | 0.70633 | 277.44 | 570.47 | 934.95 | 453.23 |

## Across-seed Stage C summary

Cells show mean ? sample SD [observed min?max] across seeds 42?44. Response statistics are completed-task-only. Queue length and queue waiting duration are separate columns and use the definitions above. Full summaries for P50/P90, task counts, maxima, utilization, and decision overhead are in `stage_c_seed_statistics.csv`.

| Trace | Policy | Miss ratio | Mean response ms | P95 ms | P99 ms | Completed/min | Expired waiting | Mean waiting queue (summed) | Mean queue wait ms | Mean edge CPU utilization | Mean decision wall ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stable | Random | 0.8065 ? 0.000 [0.8063?0.8069] | 318.6714 ? 0.194 [318.4892?318.8750] | 826.4318 ? 9.072 [815.9587?831.8589] | 1,149.8146 ? 16.100 [1,133.6502?1,165.8488] | 330.9444 ? 0.628 [330.2222?331.3667] | 8,727.0000 ? 72.808 [8,667.0000?8,808.0000] | 0.2196 ? 0.004 [0.2159?0.2240] | 30.7902 ? 0.519 [30.2876?31.3240] | 0.2931 ? 0.001 [0.2925?0.2937] | 0.0029 ? 0.000 [0.0024?0.0031] |
| Stable | RoundRobin | 0.7155 ? 0.002 [0.7140?0.7183] | 262.3346 ? 0.763 [261.8370?263.2131] | 522.2715 ? 2.335 [519.8723?524.5366] | 628.2571 ? 3.782 [624.4170?631.9790] | 396.6741 ? 0.701 [395.8667?397.1222] | 2,811.3333 ? 69.960 [2,749.0000?2,887.0000] | 0.0830 ? 0.002 [0.0805?0.0853] | 11.6313 ? 0.323 [11.2884?11.9289] | 0.4168 ? 0.001 [0.4162?0.4175] | 0.0012 ? 0.000 [0.0012?0.0012] |
| Stable | Greedy | 0.6974 ? 0.002 [0.6952?0.6998] | 275.0988 ? 0.862 [274.5221?276.0900] | 561.8806 ? 0.376 [561.4480?562.1324] | 916.4019 ? 10.305 [908.3210?928.0066] | 423.8037 ? 1.036 [422.8111?424.8778] | 369.6667 ? 13.317 [355.0000?381.0000] | 0.0163 ? 0.001 [0.0157?0.0172] | 2.2921 ? 0.106 [2.2053?2.4097] | 0.4264 ? 0.000 [0.4262?0.4269] | 0.0042 ? 0.000 [0.0041?0.0043] |
| Variable | Random | 0.8102 ? 0.002 [0.8085?0.8119] | 317.8630 ? 0.896 [316.8357?318.4841] | 818.9992 ? 2.986 [816.0970?822.0633] | 1,149.1263 ? 6.800 [1,143.7535?1,156.7721] | 348.4000 ? 1.478 [346.7222?349.5111] | 9,882.0000 ? 68.790 [9,820.0000?9,956.0000] | 0.2484 ? 0.001 [0.2471?0.2491] | 32.5278 ? 0.008 [32.5227?32.5371] | 0.3094 ? 0.001 [0.3086?0.3099] | 0.0052 ? 0.002 [0.0030?0.0068] |
| Variable | RoundRobin | 0.7223 ? 0.003 [0.7188?0.7248] | 262.8411 ? 0.893 [261.8619?263.6113] | 522.9653 ? 1.587 [521.3567?524.5299] | 628.5100 ? 2.673 [626.7537?631.5856] | 418.2148 ? 1.634 [416.3667?419.4667] | 3,598.6667 ? 41.885 [3,552.0000?3,633.0000] | 0.1054 ? 0.001 [0.1049?0.1060] | 13.7965 ? 0.091 [13.6910?13.8533] | 0.4387 ? 0.001 [0.4377?0.4404] | 0.0017 ? 0.001 [0.0011?0.0027] |
| Variable | Greedy | 0.7044 ? 0.003 [0.7015?0.7063] | 277.5068 ? 1.010 [276.5292?278.5466] | 570.8492 ? 3.744 [567.3065?574.7672] | 939.6329 ? 11.374 [931.3454?952.6008] | 451.7148 ? 2.211 [449.1778?453.2333] | 583.6667 ? 13.868 [572.0000?599.0000] | 0.0254 ? 0.000 [0.0254?0.0254] | 3.3237 ? 0.014 [3.3149?3.3402] | 0.4515 ? 0.002 [0.4500?0.4532] | 0.0077 ? 0.004 [0.0036?0.0099] |
| Transition | Random | 0.8098 ? 0.002 [0.8073?0.8114] | 317.8722 ? 0.725 [317.0453?318.3987] | 818.2888 ? 4.407 [814.3990?823.0756] | 1,150.9557 ? 9.220 [1,144.0347?1,161.4219] | 341.7185 ? 1.179 [340.5111?342.8667] | 9,591.6667 ? 87.231 [9,501.0000?9,675.0000] | 0.2409 ? 0.001 [0.2405?0.2415] | 32.2496 ? 0.153 [32.0738?32.3552] | 0.3026 ? 0.001 [0.3016?0.3035] | 0.0069 ? 0.000 [0.0069?0.0070] |
| Transition | RoundRobin | 0.7221 ? 0.002 [0.7198?0.7240] | 262.7741 ? 0.912 [261.9164?263.7326] | 522.2339 ? 1.608 [521.2112?524.0875] | 627.5602 ? 1.778 [626.5177?629.6136] | 409.3259 ? 2.374 [407.0667?411.8000] | 3,507.0000 ? 34.176 [3,471.0000?3,539.0000] | 0.1021 ? 0.001 [0.1014?0.1031] | 13.6665 ? 0.149 [13.5043?13.7974] | 0.4295 ? 0.003 [0.4257?0.4318] | 0.0027 ? 0.000 [0.0027?0.0027] |
| Transition | Greedy | 0.7039 ? 0.002 [0.7024?0.7056] | 277.6314 ? 1.074 [276.6516?278.7794] | 570.6669 ? 2.843 [568.3370?573.8350] | 937.8916 ? 7.179 [931.4293?945.6193] | 441.6593 ? 2.594 [438.8222?443.9111] | 597.0000 ? 49.960 [557.0000?653.0000] | 0.0260 ? 0.000 [0.0256?0.0263] | 3.4803 ? 0.066 [3.4088?3.5375] | 0.4416 ? 0.004 [0.4375?0.4438] | 0.0098 ? 0.000 [0.0096?0.0099] |

## Load comparison with Stages A and B

The 10% results are Stage A for stable and Stage B for variable/transition. Values below are seed means at 10% ? 40%; the corresponding standard deviations and ranges at both loads are included in `load_comparison_10_vs_40.csv` and `stage_c_seed_statistics.csv`. The 10% and 40% schedules are different schedules generated under the same seed bundle and trace, not identical task streams.

| Trace | Policy | Deadline miss ratio | Mean response ms | P95 response ms | Completed/min | Expired waiting | Mean queue length sum | Mean queue wait ms | Mean edge CPU utilization |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | Random | 0.7665 ? 0.8065 | 329.8087 ? 318.6714 | 884.1280 ? 826.4318 | 98.9852 ? 330.9444 | 683.0000 ? 8,727.0000 | 0.0174 ? 0.2196 | 9.7686 ? 30.7902 | 0.0864 ? 0.2931 |
| Stable | RoundRobin | 0.6849 ? 0.7155 | 262.1790 ? 262.3346 | 522.4707 ? 522.2715 | 106.3889 ? 396.6741 | 16.6667 ? 2,811.3333 | 0.0005 ? 0.0830 | 0.2607 ? 11.6313 | 0.1139 ? 0.4168 |
| Stable | Greedy | 0.6798 ? 0.6974 | 262.2915 ? 275.0988 | 503.3796 ? 561.8806 | 106.5741 ? 423.8037 | 0.0000 ? 369.6667 | 0.0000 ? 0.0163 | 0.0059 ? 2.2921 | 0.1139 ? 0.4264 |
| Variable | Random | 0.7678 ? 0.8102 | 329.2325 ? 317.8630 | 881.4185 ? 818.9992 | 106.1593 ? 348.4000 | 802.3333 ? 9,882.0000 | 0.0203 ? 0.2484 | 10.5562 ? 32.5278 | 0.0926 ? 0.3094 |
| Variable | RoundRobin | 0.6848 ? 0.7223 | 261.7933 ? 262.8411 | 522.5434 ? 522.9653 | 114.8481 ? 418.2148 | 20.3333 ? 3,598.6667 | 0.0006 ? 0.1054 | 0.2976 ? 13.7965 | 0.1228 ? 0.4387 |
| Variable | Greedy | 0.6801 ? 0.7044 | 262.2574 ? 277.5068 | 503.2912 ? 570.8492 | 115.0630 ? 451.7148 | 1.0000 ? 583.6667 | 0.0000 ? 0.0254 | 0.0084 ? 3.3237 | 0.1229 ? 0.4515 |
| Transition | Random | 0.7679 ? 0.8098 | 329.4407 ? 317.8722 | 883.1846 ? 818.2888 | 104.6778 ? 341.7185 | 811.0000 ? 9,591.6667 | 0.0203 ? 0.2409 | 10.7362 ? 32.2496 | 0.0911 ? 0.3026 |
| Transition | RoundRobin | 0.6853 ? 0.7221 | 261.9443 ? 262.7741 | 521.9058 ? 522.2339 | 113.4296 ? 409.3259 | 23.3333 ? 3,507.0000 | 0.0008 ? 0.1021 | 0.4002 ? 13.6665 | 0.1213 ? 0.4295 |
| Transition | Greedy | 0.6787 ? 0.7039 | 262.2146 ? 277.6314 | 504.6122 ? 570.6669 | 113.6889 ? 441.6593 | 0.0000 ? 597.0000 | 0.0000 ? 0.0260 | 0.0025 ? 3.4803 | 0.1213 ? 0.4416 |

## Findings and interpretation

- At 40%, mean arrival counts were about 38.5k stable, 41.2k variable, and 40.3k transition. For each trace/seed, arrival schedules were shared by all algorithms. The equal target-load label is calibrated relative to each trace and does not force equal realized counts.
- Across all three traces, Random had the most waiting expirations (about 8.7k?9.9k per run), Round Robin about 2.8k?3.6k, and Greedy about 0.37k?0.60k. There were no queue-full rejections or residual tasks after drain in these runs.
- Deadline-miss ratios increased from 10% to 40% for each matching trace/policy. Edge busy-time utilization and queue lengths/wait durations also increased. Those within-trace changes are consistent with increased offered load, but are descriptive results from only three seeds.
- **Do not interpret Random?s lower mean response at 40% as an improvement.** At the higher load many more tasks expire while waiting and are therefore absent from completed-task latency distributions. This completed-only selection makes latency conditional on completion; the larger expiry counts and deadline-miss ratios show the missing workload outcomes.
- Greedy?s mean and tail latency worsened relative to 10% more than Round Robin?s. Resource-level seed-42 summaries show that Greedy sent roughly 1.65k?1.99k tasks to Local across these traces; those local completions averaged about 627?630 ms, with local P95 about 1.19?1.20 s and P99 about 1.31?1.33 s. Round Robin sends no tasks to Local. This is a verified contributor to Greedy?s longer aggregate tail at 40%; it reflects the existing policy and slower local execution model, not an Alibaba-derived property.
- Workload-shape comparisons are not isolated causal tests: each trace has its own providerRPC_MCR series and ? calibration. Similar outcomes across these three selected instances do not establish that variability or the minute-60 transition has no effect. Three seeds do not support statistical-superiority claims.
- Queue length plots show waiting-task occupancy only; queue-wait plots show durations only. Neither is labeled CPU utilization. The SVGs use seed means with min?max whiskers.

## Validation

The runner manifest completed all 9 trace/load/seed configurations and lists 27 unique algorithm runs. `stage_c_validation.json` records the per-run checks. All passed:

- Scheduled = arrived = task CSV rows; completed = completed task rows = completed latency sample count.
- On-time + late = completed. Arrivals partition into completed, waiting-expired, rejected, residual waiting, and residual in-service. Deadline misses reconcile to late completions, waiting expirations, and overdue residuals.
- One schedule SHA-256 per trace/seed is shared across all three policies. Ordered task/provenance SHA-256 values also match across policies. Independent replay cursors are created by the existing runner.
- All runs use the same configured 5,400,000 ms arrival horizon, 10 ms step, and 60,000 ms drain timeout. Per-run metadata, five expected episode artifacts, five resource rows, and time-series row counts were checked; time-series rows equal actual simulated steps.
- No duplicated or missing manifest run keys. Round Robin attempted destinations are only Edge 1?4. Energy fields are null/unavailable.

## Outputs

Experiment directory:

```text
E:\futurellm-mec\experiments\results\phase4\phase4-stage-c-all-traces-40pct-20261124\phase4-baselines-20261124T081221.365059Z
```

It contains 27 raw episode directories, `experiment_matrix.json`, `stage_c_comparison.csv` (one row per run), `stage_c_validation.json`, `stage_c_seed_statistics.csv` (Stage A/B/C mean, sample SD, min, max by trace/policy/metric), `load_comparison_10_vs_40.csv`, and `plots/` with 11 SVGs. Plots separate queue length from queue waiting duration and include both 40% trace comparisons and selected 10%-versus-40% comparisons. Stage A/B original artifacts were read only.

## Stage C status

**Stage C complete; all 27 runs and validations passed. Stage D (70% load) has not been started.** No Alibaba data, task distributions, ? calibration, policies, rewards, capacities, state/action dimensions, timing, queue behavior, or instrumentation semantics were modified.
